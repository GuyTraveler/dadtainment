//! LiteRT's CPU inference, loaded at run time (its C API: `libLiteRt.dll`
//! / `.so` / `.dylib` from Google's `ai-edge-litert` package, Apache-2.0), for
//! the steps that need a float model's activations: the hexagon model's
//! equalization peaks and calibration ranges.
//!
//! Those steps were written against the Python interpreter with
//! `experimental_preserve_all_tensors=True`: LiteRT's builtin kernels with
//! its default XNNPACK delegate, every intermediate tensor kept. The C API
//! keeps no intermediates, and this build applies no default delegate, so:
//! - the model is rewritten with the wanted tensors as extra subgraph
//!   outputs (each op computes the same values; the outputs just get their
//!   own memory, as `preserve_all_tensors` gives every tensor);
//! - XNNPACK is added explicitly (`TfLiteXNNPackDelegateCreate`, default
//!   options, the interpreter's thread count) over the builtin kernels.
//! Checked against the Python interpreter (ai-edge-litert 2.3.0): the same
//! activations bit for bit (on the same CPU: XNNPACK picks its kernels by
//! instruction set, so another machine may round differently).

use crate::Model;
use std::ffi::{CString, c_char, c_int, c_void};

type P = *mut c_void;

#[cfg(windows)]
mod os {
    use super::P;
    use std::ffi::c_char;
    unsafe extern "system" {
        fn LoadLibraryW(name: *const u16) -> P;
        fn GetProcAddress(lib: P, name: *const c_char) -> P;
    }
    pub fn open(path: &str) -> P {
        let w: Vec<u16> = path.encode_utf16().chain([0]).collect();
        // SAFETY: a NUL-terminated wide string.
        unsafe { LoadLibraryW(w.as_ptr()) }
    }
    pub fn sym(lib: P, name: *const c_char) -> P {
        // SAFETY: a library handle and a NUL-terminated name.
        unsafe { GetProcAddress(lib, name) }
    }
}

#[cfg(not(windows))]
mod os {
    use super::P;
    use std::ffi::{CString, c_char, c_int};
    #[link(name = "dl")]
    unsafe extern "C" {
        fn dlopen(name: *const c_char, flags: c_int) -> P;
        fn dlsym(lib: P, name: *const c_char) -> P;
    }
    pub fn open(path: &str) -> P {
        let c = CString::new(path).unwrap_or_default();
        // SAFETY: a NUL-terminated path; RTLD_NOW.
        unsafe { dlopen(c.as_ptr(), 2) }
    }
    pub fn sym(lib: P, name: *const c_char) -> P {
        // SAFETY: a library handle and a NUL-terminated name.
        unsafe { dlsym(lib, name) }
    }
}

/// The library's default name in the folder `--litert` / `LITERT_LIB`
/// points at (or the path itself).
#[cfg(windows)]
const LIB_NAME: &str = "libLiteRt.dll";
#[cfg(target_os = "macos")]
const LIB_NAME: &str = "libLiteRt.dylib";
#[cfg(not(any(windows, target_os = "macos")))]
const LIB_NAME: &str = "libLiteRt.so";

struct Api {
    model_create: unsafe extern "C" fn(*const c_void, usize) -> P,
    model_delete: unsafe extern "C" fn(P),
    options_create: unsafe extern "C" fn() -> P,
    options_delete: unsafe extern "C" fn(P),
    options_threads: unsafe extern "C" fn(P, i32),
    options_add_delegate: unsafe extern "C" fn(P, P),
    create: unsafe extern "C" fn(P, P) -> P,
    delete: unsafe extern "C" fn(P),
    allocate: unsafe extern "C" fn(P) -> c_int,
    invoke: unsafe extern "C" fn(P) -> c_int,
    input_tensor: unsafe extern "C" fn(P, i32) -> P,
    output_count: unsafe extern "C" fn(P) -> i32,
    output_tensor: unsafe extern "C" fn(P, i32) -> *const c_void,
    byte_size: unsafe extern "C" fn(*const c_void) -> usize,
    data: unsafe extern "C" fn(*const c_void) -> P,
    // TfLiteXNNPackDelegateOptions is returned by value; it is far smaller
    // than this buffer (num_threads is its first field, an int32).
    xnn_default: unsafe extern "C" fn(*mut [u8; 512]) -> P,
    xnn_create: unsafe extern "C" fn(*const [u8; 512]) -> P,
    xnn_delete: unsafe extern "C" fn(P),
}

fn load_api(path: &str) -> Result<Api, String> {
    let lib = os::open(path);
    if lib.is_null() {
        return Err(format!("could not load LiteRT from {path}"));
    }
    fn get<T>(lib: P, name: &str) -> Result<T, String> {
        let c = CString::new(name).unwrap();
        let p = os::sym(lib, c.as_ptr() as *const c_char);
        if p.is_null() {
            return Err(format!("LiteRT has no {name}"));
        }
        // SAFETY: `T` is the C signature of `name` (c_api.h,
        // xnnpack_delegate.h; a struct returned by value is a hidden
        // pointer argument on x86-64 and arm64 alike).
        Ok(unsafe { std::mem::transmute_copy::<P, T>(&p) })
    }
    Ok(Api {
        model_create: get(lib, "TfLiteModelCreate")?,
        model_delete: get(lib, "TfLiteModelDelete")?,
        options_create: get(lib, "TfLiteInterpreterOptionsCreate")?,
        options_delete: get(lib, "TfLiteInterpreterOptionsDelete")?,
        options_threads: get(lib, "TfLiteInterpreterOptionsSetNumThreads")?,
        options_add_delegate: get(lib, "TfLiteInterpreterOptionsAddDelegate")?,
        create: get(lib, "TfLiteInterpreterCreate")?,
        delete: get(lib, "TfLiteInterpreterDelete")?,
        allocate: get(lib, "TfLiteInterpreterAllocateTensors")?,
        invoke: get(lib, "TfLiteInterpreterInvoke")?,
        input_tensor: get(lib, "TfLiteInterpreterGetInputTensor")?,
        output_count: get(lib, "TfLiteInterpreterGetOutputTensorCount")?,
        output_tensor: get(lib, "TfLiteInterpreterGetOutputTensor")?,
        byte_size: get(lib, "TfLiteTensorByteSize")?,
        data: get(lib, "TfLiteTensorData")?,
        xnn_default: get(lib, "TfLiteXNNPackDelegateOptionsDefault")?,
        xnn_create: get(lib, "TfLiteXNNPackDelegateCreate")?,
        xnn_delete: get(lib, "TfLiteXNNPackDelegateDelete")?,
    })
}

/// Where the LiteRT library is: `--litert`'s value, else `LITERT_LIB`
/// (a file, or a folder holding it).
pub fn lib_path(arg: Option<&str>) -> Result<String, String> {
    let p = match arg {
        Some(p) => p.to_string(),
        None => std::env::var("LITERT_LIB").map_err(|_| {
            "no LiteRT library: pass --litert <libLiteRt> or set LITERT_LIB \
             (tools/hexagon/fetch_litert.sh downloads it)"
                .to_string()
        })?,
    };
    let path = std::path::Path::new(&p);
    Ok(if path.is_dir() {
        path.join(LIB_NAME).to_string_lossy().into_owned()
    } else {
        p
    })
}

/// A model on LiteRT (builtin kernels + XNNPACK), with chosen tensors
/// readable after each run.
pub struct Runner {
    api: Api,
    model: P,
    interp: P,
    xnnpack: P,
    /// Each watched tensor's output slot.
    slots: Vec<i32>,
    /// Byte sizes of the watched tensors, in `watch` order.
    pub sizes: Vec<usize>,
}

impl Runner {
    /// `watch`: tensor indices of the first subgraph to read after each run.
    pub fn new(lib: &str, model: &Model, watch: &[i32], threads: i32) -> Result<Runner, String> {
        let api = load_api(lib)?;
        let mut m = model.clone();
        let sg = m
            .subgraphs
            .as_mut()
            .and_then(|s| s.first_mut())
            .ok_or("no subgraph")?;
        let outs = sg.outputs.get_or_insert_with(Vec::new);
        let mut slots = Vec::with_capacity(watch.len());
        for &t in watch {
            match outs.iter().position(|&o| o == t) {
                Some(k) => slots.push(k as i32),
                None => {
                    slots.push(outs.len() as i32);
                    outs.push(t);
                }
            }
        }
        let n_outs = outs.len() as i32;
        // Leaked: LiteRT reads the model bytes for the model's lifetime.
        let bytes: &'static [u8] = Box::leak(m.to_bytes().into_boxed_slice());
        // SAFETY: LiteRT's C API, used as c_api.h documents, with handles it
        // returned.
        unsafe {
            let model_h = (api.model_create)(bytes.as_ptr() as _, bytes.len());
            if model_h.is_null() {
                return Err("LiteRT could not read the model".into());
            }
            let mut xo = Box::new([0u8; 512]);
            (api.xnn_default)(&mut *xo);
            xo[0..4].copy_from_slice(&threads.to_le_bytes());
            let xnnpack = (api.xnn_create)(&*xo);
            let o = (api.options_create)();
            (api.options_threads)(o, threads);
            (api.options_add_delegate)(o, xnnpack);
            let interp = (api.create)(model_h, o);
            (api.options_delete)(o);
            if interp.is_null() || (api.allocate)(interp) != 0 {
                return Err("LiteRT could not prepare the model".into());
            }
            let n = (api.output_count)(interp);
            if n != n_outs {
                return Err("LiteRT: unexpected output count".into());
            }
            let sizes = slots
                .iter()
                .map(|&k| (api.byte_size)((api.output_tensor)(interp, k)))
                .collect();
            Ok(Runner {
                api,
                model: model_h,
                interp,
                xnnpack,
                slots,
                sizes,
            })
        }
    }

    /// Runs one input (the first input tensor's raw bytes).
    pub fn run(&mut self, input: &[u8]) -> Result<(), String> {
        // SAFETY: handles from `new`; the copy is bounded by the tensor's size.
        unsafe {
            let t = (self.api.input_tensor)(self.interp, 0);
            let n = (self.api.byte_size)(t);
            if n != input.len() {
                return Err(format!(
                    "input is {} bytes, the model takes {n}",
                    input.len()
                ));
            }
            std::ptr::copy_nonoverlapping(input.as_ptr(), (self.api.data)(t) as *mut u8, n);
            if (self.api.invoke)(self.interp) != 0 {
                return Err("LiteRT: invoke failed".into());
            }
        }
        Ok(())
    }

    /// The k-th watched tensor's bytes after the last run.
    pub fn watched(&self, k: usize) -> &[u8] {
        // SAFETY: an output tensor of `interp`, valid until the next run.
        unsafe {
            let t = (self.api.output_tensor)(self.interp, self.slots[k]);
            std::slice::from_raw_parts((self.api.data)(t) as *const u8, self.sizes[k])
        }
    }

    /// The k-th watched tensor as float32 values.
    pub fn watched_f32(&self, k: usize) -> Vec<f32> {
        self.watched(k)
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect()
    }
}

impl Drop for Runner {
    fn drop(&mut self) {
        // SAFETY: handles from `new`, deleted once.
        unsafe {
            (self.api.delete)(self.interp);
            (self.api.model_delete)(self.model);
            (self.api.xnn_delete)(self.xnnpack);
        }
    }
}

/// Frames of a `pose-eval frames bin` file (uint8 RGBA, back to back),
/// read one at a time.
pub struct Frames {
    file: std::io::BufReader<std::fs::File>,
    pub frame_bytes: usize,
    pub count: usize,
}

impl Frames {
    pub fn open(path: &str, frame_bytes: usize) -> Result<Frames, String> {
        let f = std::fs::File::open(path).map_err(|e| format!("{path}: {e}"))?;
        let len = f.metadata().map_err(|e| e.to_string())?.len() as usize;
        if len % frame_bytes != 0 {
            return Err(format!(
                "{path}: not a whole number of {frame_bytes}-byte frames"
            ));
        }
        Ok(Frames {
            file: std::io::BufReader::new(f),
            frame_bytes,
            count: len / frame_bytes,
        })
    }

    pub fn next_into(&mut self, buf: &mut Vec<u8>) -> Result<(), String> {
        use std::io::Read;
        buf.resize(self.frame_bytes, 0);
        self.file.read_exact(buf).map_err(|e| e.to_string())
    }
}
