//! MoveNet on a phone's NPU through LiteRT's CompiledModel API (LiteRT 2.x,
//! `libLiteRt.so`), for NPUs NNAPI doesn't reach or that Google is retiring
//! NNAPI for: Google Tensor, newer Snapdragons, MediaTek.
//!
//! The model is compiled ahead of time for each NPU (one asset per SoC,
//! `movenet_heads_512x288.npu.<soc>.tflite`, e.g. `tensor_g4`: the
//! `ro.soc.model` lower-cased, spaces as underscores) and the app only runs
//! it: LiteRT hands it to the vendor's dispatch library
//! (`libLiteRtDispatch_<Vendor>.so`, Google's Maven package
//! `litert-npu-runtime-<vendor>`, Apache-2.0), which loads the NPU code. On
//! Google Tensor that goes through the phone's `libedgetpu_litert.so`, which
//! lets apps run compiled code but not compile it; models for a Tensor G4
//! are compiled on a phone from `adb shell` with Google's own compiler
//! plugin (tools/litert-npu-probe; docs/DEVICES.md).
//!
//! Loaded at run time: builds or phones without the runtime, the dispatch
//! library or a model for their SoC just don't offer "npu".

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::sync::OnceLock;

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
const TAG_DISPATCH_DIR: i32 = 1;
const ACCEL_NPU: i32 = 4;
const LOCK_READ: i32 = 0;
const LOCK_WRITE: i32 = 1;
/// kLiteRtTensorBufferTypeDmaBuf (litert_tensor_buffer_types.h).
const BUFFER_DMA_BUF: i32 = 4;

unsafe extern "C" {
    fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dladdr(addr: *const c_void, info: *mut DlInfo) -> c_int;
}

#[repr(C)]
struct DlInfo {
    fname: *const c_char,
    fbase: *mut c_void,
    sname: *const c_char,
    saddr: *mut c_void,
}

/// The LiteRT 2.x C functions used (litert/c, v2.3.0).
struct Api {
    create_env: unsafe extern "C" fn(i32, *const EnvOption, *mut H) -> Status,
    destroy_env: unsafe extern "C" fn(H),
    model_from_buffer: unsafe extern "C" fn(H, *const c_void, usize, *mut H) -> Status,
    destroy_model: unsafe extern "C" fn(H),
    create_options: unsafe extern "C" fn(*mut H) -> Status,
    destroy_options: unsafe extern "C" fn(H),
    set_accel: unsafe extern "C" fn(H, i32) -> Status,
    create_compiled: unsafe extern "C" fn(H, H, H, *mut H) -> Status,
    destroy_compiled: unsafe extern "C" fn(H),
    fully_accelerated: unsafe extern "C" fn(H, *mut bool) -> Status,
    signature: unsafe extern "C" fn(H, usize, *mut H) -> Status,
    num_inputs: unsafe extern "C" fn(H, *mut usize) -> Status,
    num_outputs: unsafe extern "C" fn(H, *mut usize) -> Status,
    input_tensor: unsafe extern "C" fn(H, usize, *mut H) -> Status,
    output_tensor: unsafe extern "C" fn(H, usize, *mut H) -> Status,
    ranked_type: unsafe extern "C" fn(H, *mut [u32; 18]) -> Status,
    input_reqs: unsafe extern "C" fn(H, usize, usize, *mut H) -> Status,
    output_reqs: unsafe extern "C" fn(H, usize, usize, *mut H) -> Status,
    managed_buffer: unsafe extern "C" fn(H, *const [u32; 18], H, *mut H) -> Status,
    managed_typed: unsafe extern "C" fn(H, i32, *const [u32; 18], usize, *mut H) -> Status,
    reqs_size: unsafe extern "C" fn(H, *mut usize) -> Status,
    reqs_num_types: unsafe extern "C" fn(H, *mut i32) -> Status,
    reqs_type: unsafe extern "C" fn(H, i32, *mut i32) -> Status,
    destroy_buffer: unsafe extern "C" fn(H),
    buffer_size: unsafe extern "C" fn(H, *mut usize) -> Status,
    lock: unsafe extern "C" fn(H, *mut *mut c_void, i32) -> Status,
    unlock: unsafe extern "C" fn(H) -> Status,
    run: unsafe extern "C" fn(H, usize, usize, *mut H, usize, *mut H) -> Status,
    create_opaque: unsafe extern "C" fn(
        *const c_char,
        *mut c_void,
        Option<unsafe extern "C" fn(*mut c_void)>,
        *mut H,
    ) -> Status,
    add_opaque: unsafe extern "C" fn(H, H) -> Status,
}

unsafe extern "C" {
    fn strdup(s: *const c_char) -> *mut c_char;
    fn free(p: *mut c_void);
}

unsafe extern "C" fn free_payload(p: *mut c_void) {
    // SAFETY: a strdup'ed payload, freed once by LiteRT.
    unsafe { free(p) }
}

/// Google Tensor's TPU clock policy for the dispatch library
/// (LiteRtGoogleTensorOptionsPerformanceMode): 4 = sustained performance,
/// for long-running work without thermal throttling (a game at 30 frames
/// a second); `--ei npuperf <0-5>` to compare others.
const TENSOR_SUSTAINED: i32 = 4;

// SAFETY: function pointers into a library that stays loaded.
unsafe impl Send for Api {}
unsafe impl Sync for Api {}

unsafe fn sym<T>(lib: H, name: &CStr) -> Result<T, String> {
    // SAFETY: the caller names a symbol whose C signature matches `T`.
    unsafe {
        let p = dlsym(lib, name.as_ptr());
        if p.is_null() {
            return Err(format!("LiteRT 2 has no {}", name.to_string_lossy()));
        }
        Ok(std::mem::transmute_copy::<H, T>(&p))
    }
}

fn api() -> Result<&'static Api, String> {
    static API: OnceLock<Result<Api, String>> = OnceLock::new();
    API.get_or_init(|| {
        // SAFETY: loading LiteRT's runtime by name (local symbols: the
        // older interpreter library may be loaded too).
        let lib = unsafe { dlopen(c"libLiteRt.so".as_ptr(), 2) };
        if lib.is_null() {
            return Err("no LiteRT 2 runtime in this build".into());
        }
        // SAFETY: signatures from litert/c (v2.3.0).
        unsafe {
            Ok(Api {
                create_env: sym(lib, c"LiteRtCreateEnvironment")?,
                destroy_env: sym(lib, c"LiteRtDestroyEnvironment")?,
                model_from_buffer: sym(lib, c"LiteRtCreateModelFromBuffer")?,
                destroy_model: sym(lib, c"LiteRtDestroyModel")?,
                create_options: sym(lib, c"LiteRtCreateOptions")?,
                destroy_options: sym(lib, c"LiteRtDestroyOptions")?,
                set_accel: sym(lib, c"LiteRtSetOptionsHardwareAccelerators")?,
                create_compiled: sym(lib, c"LiteRtCreateCompiledModel")?,
                destroy_compiled: sym(lib, c"LiteRtDestroyCompiledModel")?,
                fully_accelerated: sym(lib, c"LiteRtCompiledModelIsFullyAccelerated")?,
                signature: sym(lib, c"LiteRtGetModelSignature")?,
                num_inputs: sym(lib, c"LiteRtGetNumSignatureInputs")?,
                num_outputs: sym(lib, c"LiteRtGetNumSignatureOutputs")?,
                input_tensor: sym(lib, c"LiteRtGetSignatureInputTensorByIndex")?,
                output_tensor: sym(lib, c"LiteRtGetSignatureOutputTensorByIndex")?,
                ranked_type: sym(lib, c"LiteRtGetRankedTensorType")?,
                input_reqs: sym(lib, c"LiteRtGetCompiledModelInputBufferRequirements")?,
                output_reqs: sym(lib, c"LiteRtGetCompiledModelOutputBufferRequirements")?,
                managed_buffer: sym(lib, c"LiteRtCreateManagedTensorBufferFromRequirements")?,
                managed_typed: sym(lib, c"LiteRtCreateManagedTensorBuffer")?,
                reqs_size: sym(lib, c"LiteRtGetTensorBufferRequirementsBufferSize")?,
                reqs_num_types: sym(
                    lib,
                    c"LiteRtGetNumTensorBufferRequirementsSupportedBufferTypes",
                )?,
                reqs_type: sym(
                    lib,
                    c"LiteRtGetTensorBufferRequirementsSupportedTensorBufferType",
                )?,
                destroy_buffer: sym(lib, c"LiteRtDestroyTensorBuffer")?,
                buffer_size: sym(lib, c"LiteRtGetTensorBufferSize")?,
                lock: sym(lib, c"LiteRtLockTensorBuffer")?,
                unlock: sym(lib, c"LiteRtUnlockTensorBuffer")?,
                run: sym(lib, c"LiteRtRunCompiledModel")?,
                create_opaque: sym(lib, c"LiteRtCreateOpaqueOptions")?,
                add_opaque: sym(lib, c"LiteRtAddOpaqueOptions")?,
            })
        }
    })
    .as_ref()
    .map_err(|e| e.clone())
}

/// This phone's NPU model asset name: from `ro.soc.model` ("Tensor G4" ->
/// "tensor_g4", "SM8650" -> "sm8650").
pub fn model_asset() -> Option<String> {
    let soc = crate::platform::device::soc_model()?;
    let id: String = soc
        .trim()
        .to_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    (!id.is_empty()).then(|| format!("movenet_heads_512x288.npu.{id}.tflite"))
}

/// The folder the APK's native libraries were extracted to (where the
/// vendor dispatch library is): this library's own folder.
fn native_lib_dir() -> Option<String> {
    let mut info = DlInfo {
        fname: std::ptr::null(),
        fbase: std::ptr::null_mut(),
        sname: std::ptr::null(),
        saddr: std::ptr::null_mut(),
    };
    // SAFETY: dladdr on a function of this library.
    if unsafe { dladdr(native_lib_dir as *const c_void, &mut info) } == 0 || info.fname.is_null() {
        return None;
    }
    // SAFETY: a path string from the dynamic linker.
    let path = unsafe { CStr::from_ptr(info.fname) }
        .to_string_lossy()
        .into_owned();
    Some(
        std::path::Path::new(&path)
            .parent()?
            .to_string_lossy()
            .into_owned(),
    )
}

/// One output: its tensor buffer and NHWC shape.
#[derive(Clone, Copy)]
pub struct Output {
    buffer: H,
    pub h: usize,
    pub w: usize,
    pub c: usize,
}

/// A compiled NPU model with its input and output buffers.
pub struct NpuModel {
    api: &'static Api,
    _bytes: Vec<u8>,
    env: H,
    model: H,
    compiled: H,
    input: H,
    pub in_w: usize,
    pub in_h: usize,
    /// The outputs in the model's order.
    pub outputs: Vec<Output>,
}

// SAFETY: used from one thread at a time (the frame thread).
unsafe impl Send for NpuModel {}

impl Drop for NpuModel {
    fn drop(&mut self) {
        // SAFETY: handles created in `new`.
        unsafe {
            (self.api.destroy_buffer)(self.input);
            for o in &self.outputs {
                (self.api.destroy_buffer)(o.buffer);
            }
            (self.api.destroy_compiled)(self.compiled);
            (self.api.destroy_model)(self.model);
            (self.api.destroy_env)(self.env);
        }
    }
}

fn check(what: &str, s: Status) -> Result<(), String> {
    if s == 0 {
        Ok(())
    } else {
        Err(format!("{what}: LiteRT status {s}"))
    }
}

/// Dimensions of a LiteRtRankedTensorType (element type, then the layout:
/// rank in the low 7 bits, then up to 8 dimensions).
fn dims(ty: &[u32; 18]) -> Vec<usize> {
    let rank = (ty[1] & 0x7f) as usize;
    ty[2..2 + rank.min(8)].iter().map(|&d| d as usize).collect()
}

impl NpuModel {
    /// Loads an ahead-of-time compiled model; fails unless it runs wholly on the NPU.
    pub fn new(bytes: Vec<u8>) -> Result<NpuModel, String> {
        let api = api()?;
        let dir = CString::new(native_lib_dir().ok_or("no native library folder")?)
            .map_err(|e| e.to_string())?;
        let options = [EnvOption {
            tag: TAG_DISPATCH_DIR,
            value: Any {
                ty: ANY_STRING,
                value: dir.as_ptr() as u64,
            },
        }];
        // SAFETY: LiteRT C API calls with handles it returned; the model bytes
        // stay alive in the returned struct.
        unsafe {
            let mut env: H = std::ptr::null_mut();
            check(
                "environment",
                (api.create_env)(1, options.as_ptr(), &mut env),
            )?;
            let mut model: H = std::ptr::null_mut();
            if let Err(e) = check(
                "model",
                (api.model_from_buffer)(
                    env,
                    bytes.as_ptr() as *const c_void,
                    bytes.len(),
                    &mut model,
                ),
            ) {
                (api.destroy_env)(env);
                return Err(e);
            }
            let mut opts: H = std::ptr::null_mut();
            check("options", (api.create_options)(&mut opts))?;
            check("accelerators", (api.set_accel)(opts, ACCEL_NPU))?;
            // Google Tensor: the TPU's clock policy, as the vendor options
            // LiteRT passes to the dispatch library (identifier
            // "google_tensor", a TOML payload; litert_google_tensor_options.cc).
            if crate::platform::device::soc_model().is_some_and(|m| m.starts_with("Tensor")) {
                let mode = crate::platform::host::int_or("npuperf", TENSOR_SUSTAINED).clamp(0, 5);
                let toml = CString::new(format!("performance_mode = {mode}\n"))
                    .map_err(|e| e.to_string())?;
                let mut opaque: H = std::ptr::null_mut();
                if (api.create_opaque)(
                    c"google_tensor".as_ptr(),
                    strdup(toml.as_ptr()) as *mut c_void,
                    Some(free_payload),
                    &mut opaque,
                ) == 0
                {
                    (api.add_opaque)(opts, opaque);
                    bevy::log::info!("litert npu: Google Tensor performance mode {mode}");
                }
            }
            let mut compiled: H = std::ptr::null_mut();
            let s = (api.create_compiled)(env, model, opts, &mut compiled);
            (api.destroy_options)(opts);
            if s != 0 {
                (api.destroy_model)(model);
                (api.destroy_env)(env);
                return Err(format!("the NPU refused the model (LiteRT status {s})"));
            }
            let mut full = false;
            (api.fully_accelerated)(compiled, &mut full);
            let mut npu = NpuModel {
                api,
                _bytes: bytes,
                env,
                model,
                compiled,
                input: std::ptr::null_mut(),
                in_w: 0,
                in_h: 0,
                outputs: Vec::new(),
            };
            if !full {
                return Err("the model doesn't run wholly on the NPU".into());
            }
            let mut sig: H = std::ptr::null_mut();
            check("signature", (api.signature)(model, 0, &mut sig))?;
            let (mut ni, mut no) = (0usize, 0usize);
            check("inputs", (api.num_inputs)(sig, &mut ni))?;
            check("outputs", (api.num_outputs)(sig, &mut no))?;
            if ni != 1 {
                return Err(format!("{ni} inputs, expected 1"));
            }
            let buffer = |tensor_of: unsafe extern "C" fn(H, usize, *mut H) -> Status,
                          reqs_of: unsafe extern "C" fn(H, usize, usize, *mut H) -> Status,
                          i: usize|
             -> Result<(H, Vec<usize>), String> {
                let mut tensor: H = std::ptr::null_mut();
                check("tensor", tensor_of(sig, i, &mut tensor))?;
                let mut ty = [0u32; 18];
                check("tensor type", (api.ranked_type)(tensor, &mut ty))?;
                let mut reqs: H = std::ptr::null_mut();
                check("requirements", reqs_of(compiled, 0, i, &mut reqs))?;
                let mut buf: H = std::ptr::null_mut();
                // Prefer dma-buf buffers where the NPU takes them: LiteRT's
                // first choice (AHardwareBuffers) is mapped uncached for
                // the CPU, and reading the heads from it took ~36 ms a
                // frame on a Tensor G4 (dma-buf: ~1.6 ms, the same NPU
                // time; tools/litert-npu-probe).
                let mut n = 0i32;
                (api.reqs_num_types)(reqs, &mut n);
                let dma_buf = (0..n).any(|k| {
                    let mut t = 0i32;
                    (api.reqs_type)(reqs, k, &mut t) == 0 && t == BUFFER_DMA_BUF
                });
                let mut size = 0usize;
                if dma_buf
                    && (api.reqs_size)(reqs, &mut size) == 0
                    && (api.managed_typed)(env, BUFFER_DMA_BUF, &ty, size, &mut buf) == 0
                {
                    return Ok((buf, dims(&ty)));
                }
                check("buffer", (api.managed_buffer)(env, &ty, reqs, &mut buf))?;
                Ok((buf, dims(&ty)))
            };
            let (input, in_shape) = buffer(api.input_tensor, api.input_reqs, 0)?;
            npu.input = input;
            if in_shape.len() != 4 {
                return Err("unexpected input shape".into());
            }
            (npu.in_h, npu.in_w) = (in_shape[1], in_shape[2]);
            let mut size = 0usize;
            check("input size", (api.buffer_size)(input, &mut size))?;
            if size < npu.in_w * npu.in_h * 4 {
                return Err("the model's input isn't 8-bit RGBA".into());
            }
            for i in 0..no {
                let (buf, s) = buffer(api.output_tensor, api.output_reqs, i)?;
                if s.len() != 4 {
                    return Err("unexpected output shape".into());
                }
                npu.outputs.push(Output {
                    buffer: buf,
                    h: s[1],
                    w: s[2],
                    c: s[3],
                });
            }
            Ok(npu)
        }
    }

    /// Fills the input in place (`fill` gets the locked RGBA bytes).
    pub fn write_input(&mut self, fill: impl FnOnce(&mut [u8]) -> bool) -> bool {
        // SAFETY: lock/unlock of this model's input buffer.
        unsafe {
            let mut p: *mut c_void = std::ptr::null_mut();
            if (self.api.lock)(self.input, &mut p, LOCK_WRITE) != 0 {
                return false;
            }
            let ok = fill(std::slice::from_raw_parts_mut(
                p as *mut u8,
                self.in_w * self.in_h * 4,
            ));
            (self.api.unlock)(self.input);
            ok
        }
    }

    pub fn run(&mut self) -> bool {
        let mut outs: Vec<H> = self.outputs.iter().map(|o| o.buffer).collect();
        let mut ins = [self.input];
        // SAFETY: buffers belong to this compiled model.
        unsafe {
            (self.api.run)(
                self.compiled,
                0,
                1,
                ins.as_mut_ptr(),
                outs.len(),
                outs.as_mut_ptr(),
            ) == 0
        }
    }

    /// Reads the outputs (float32, in the model's order) while locked.
    pub fn read_outputs<R>(&self, read: impl FnOnce(&[&[f32]]) -> R) -> Option<R> {
        let mut views: Vec<&[f32]> = Vec::with_capacity(self.outputs.len());
        // SAFETY: each output is locked for reading until it is unlocked
        // below, after `read` has returned.
        unsafe {
            for o in &self.outputs {
                let mut p: *mut c_void = std::ptr::null_mut();
                if (self.api.lock)(o.buffer, &mut p, LOCK_READ) != 0 {
                    for done in &self.outputs[..views.len()] {
                        (self.api.unlock)(done.buffer);
                    }
                    return None;
                }
                views.push(std::slice::from_raw_parts(p as *const f32, o.h * o.w * o.c));
            }
            let r = read(&views);
            for o in &self.outputs {
                (self.api.unlock)(o.buffer);
            }
            Some(r)
        }
    }
}
