//! The EdgeTPU without NNAPI, on Google Tensor (NNAPI is deprecated): the
//! phone's own TPU runtime from the public vendor library
//! /vendor/lib64/libedgetpu_litert.so (the library LiteRT's open-source
//! Google Tensor dispatch uses; signatures from its sb_api.h, Apache-2.0).
//! The app declares it (AndroidManifest: uses-native-library), which puts it
//! in the app's linker namespace; it is loaded by name. Buffers are
//! AHardwareBuffers (the Pixel 9a's runtime rejects host memory).
//!
//! The vendor service refuses compiling inside an app (it keeps an allow
//! list of Google's own apps), but runs TPU code compiled beforehand with
//! the same library from the shell (tools/edgetpu/compile.sh); the APK
//! carries that code per chip (assets edgetpu/, `TpuEngine::for_this_phone`)
//! and the engine is checked against the CPU before use (litert.rs choose),
//! so code that doesn't fit this phone's TPU falls back to NNAPI.
//!
//! The engine runs in place: the camera frame is downscaled straight into
//! the locked input buffer and the heads are decoded from the locked output
//! buffers, with no copies (the first probe's copies of ~2.8 MB a frame
//! made it slower than NNAPI).

use std::ffi::{CStr, c_char, c_int, c_void};
use std::time::Instant;

use ndk_sys::{
    AHardwareBuffer, AHardwareBuffer_Desc, AHardwareBuffer_allocate, AHardwareBuffer_lock,
    AHardwareBuffer_release, AHardwareBuffer_unlock,
};

use super::litert::{LiteRtEngine, probe_image};
use crate::pose::movenet::POSE_FLOATS;
use crate::pose::movenet_float::{FloatDecoder, FloatHeads};
use crate::pose::scale::downscale_4_5;

unsafe extern "C" {
    fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
}

type P = *mut c_void;
type Handle = u64;
const BLOB: u32 = 0x21;
const CPU_READ_OFTEN: u64 = 3;
const CPU_WRITE_OFTEN: u64 = 3 << 4;

struct Api {
    compiler_create: unsafe extern "C" fn(*mut P) -> c_int,
    compile: unsafe extern "C" fn(
        P,
        *const c_char,
        usize,
        *const c_char,
        usize,
        *mut *mut *mut c_char,
        *mut *mut usize,
        *mut usize,
        *mut *mut c_char,
    ) -> c_int,
    init: unsafe extern "C" fn() -> c_int,
    context_create: unsafe extern "C" fn() -> P,
    set_attr: unsafe extern "C" fn(P, *const c_char, *const c_char) -> c_int,
    load_sq: unsafe extern "C" fn(P, c_int, *const c_void, usize, *mut Handle) -> c_int,
    pin_sq: unsafe extern "C" fn(P, Handle) -> c_int,
    graph_create: unsafe extern "C" fn(P) -> P,
    add_node: unsafe extern "C" fn(P, *const c_char, c_int) -> c_int,
    add_edge: unsafe extern "C" fn(P, *const c_char, c_int) -> c_int,
    annotate_edge: unsafe extern "C" fn(P, *const c_char, *const c_char, *const c_char) -> c_int,
    annotate_graph: unsafe extern "C" fn(P, *const c_char, *const c_char) -> c_int,
    connect_in: unsafe extern "C" fn(P, *const c_char, *const c_char) -> c_int,
    connect_out: unsafe extern "C" fn(P, *const c_char, *const c_char) -> c_int,
    set_in: unsafe extern "C" fn(P, *const c_char) -> c_int,
    set_out: unsafe extern "C" fn(P, *const c_char) -> c_int,
    assign: unsafe extern "C" fn(P, *const c_char, Handle, *const c_char) -> c_int,
    register_buffer: unsafe extern "C" fn(P, c_int, P, usize, *mut Handle) -> c_int,
    invocation_get: unsafe extern "C" fn(P, P) -> P,
    attach: unsafe extern "C" fn(P, P, *const c_char, Handle) -> c_int,
    prepare: unsafe extern "C" fn(P, bool) -> c_int,
    invoke: unsafe extern "C" fn(P) -> c_int,
    wait: unsafe extern "C" fn(P) -> c_int,
}

unsafe fn sym<T>(lib: P, name: &CStr) -> Result<T, String> {
    // SAFETY: the caller names a symbol whose C signature matches `T`.
    unsafe {
        let p = dlsym(lib, name.as_ptr());
        if p.is_null() {
            return Err(format!("missing {}", name.to_string_lossy()));
        }
        Ok(std::mem::transmute_copy::<P, T>(&p))
    }
}

fn load() -> Result<Api, String> {
    // SAFETY: by name (see the module notes); signatures as in sb_api.h.
    unsafe {
        let lib = dlopen(c"libedgetpu_litert.so".as_ptr(), 2);
        if lib.is_null() {
            return Err("no libedgetpu_litert.so (not a Google Tensor phone?)".into());
        }
        Ok(Api {
            compiler_create: sym(lib, c"EdgeTpuCompilerCreate")?,
            compile: sym(lib, c"EdgeTpuCompilerCompileFlatbuffer")?,
            init: sym(lib, c"thrInitialize")?,
            context_create: sym(lib, c"thrContextCreate")?,
            set_attr: sym(lib, c"thrVendorSetSystemAttributeStr")?,
            load_sq: sym(lib, c"thrLoadSqContainer")?,
            pin_sq: sym(lib, c"thrPinSqContainer")?,
            graph_create: sym(lib, c"thrGraphCreate")?,
            add_node: sym(lib, c"thrGraphAddSqNode")?,
            add_edge: sym(lib, c"thrGraphAddEdge")?,
            annotate_edge: sym(lib, c"thrGraphAnnotateEdge")?,
            annotate_graph: sym(lib, c"thrGraphAnnotateGraph")?,
            connect_in: sym(lib, c"thrGraphConnectNodeInput")?,
            connect_out: sym(lib, c"thrGraphConnectNodeOutput")?,
            set_in: sym(lib, c"thrGraphSetInputEdge")?,
            set_out: sym(lib, c"thrGraphSetOutputEdge")?,
            assign: sym(lib, c"thrGraphAssignSq")?,
            register_buffer: sym(lib, c"thrRegisterBuffer")?,
            invocation_get: sym(lib, c"thrInvocationContextGet")?,
            attach: sym(lib, c"thrInvocationContextAttachBuffer")?,
            prepare: sym(lib, c"thrInvocationContextPrepareForInvoke")?,
            invoke: sym(lib, c"thrInvocationContextInvokeOnce")?,
            wait: sym(lib, c"thrInvocationContextWait")?,
        })
    }
}

fn blob(n: usize) -> Result<*mut AHardwareBuffer, String> {
    let desc = AHardwareBuffer_Desc {
        width: n as u32,
        height: 1,
        layers: 1,
        format: BLOB,
        usage: CPU_READ_OFTEN | CPU_WRITE_OFTEN,
        stride: 0,
        rfu0: 0,
        rfu1: 0,
    };
    let mut b = std::ptr::null_mut();
    // SAFETY: a valid description and out pointer.
    if unsafe { AHardwareBuffer_allocate(&desc, &mut b) } != 0 || b.is_null() {
        return Err(format!("no {n}-byte hardware buffer"));
    }
    Ok(b)
}

/// The buffer's memory for the CPU (None if it can't be locked).
fn lock(b: *mut AHardwareBuffer, usage: u64) -> Option<*mut u8> {
    let mut p = std::ptr::null_mut();
    // SAFETY: a buffer from `blob`; unlocked by the caller.
    (unsafe { AHardwareBuffer_lock(b, usage, -1, std::ptr::null(), &mut p) } == 0 && !p.is_null())
        .then_some(p as *mut u8)
}

fn unlock(b: *mut AHardwareBuffer) {
    // SAFETY: a buffer locked by `lock`.
    unsafe {
        AHardwareBuffer_unlock(b, std::ptr::null_mut());
    }
}

fn ok(status: c_int, what: &str) -> Result<(), String> {
    if status == 0 {
        Ok(())
    } else {
        Err(format!("{what} failed ({status})"))
    }
}

/// How the model is set up on the TPU (variants measured in the probe).
#[derive(Clone, Copy, Debug)]
pub struct TpuOptions {
    /// The buffers' cache maintenance per invoke: None = the runtime's
    /// default, or "disable_cmo" / "coherent" (LiteRT's "cache_policy"
    /// edge annotation). The CPU locks and unlocks the buffers around its
    /// own access, which does the CPU side's cache work.
    pub cache_policy: Option<&'static CStr>,
    /// Keep the model resident on the TPU (thrPinSqContainer).
    pub pin: bool,
    /// Load the model through a dma-buf (as LiteRT does).
    pub dmabuf_load: bool,
    /// The TPU's performance mode (LiteRT's Google Tensor options: 0 extreme
    /// power saver, 1 power saver, 2 balanced, 3 high performance,
    /// 4 sustained performance, 5 burst): the vendor library's
    /// "edgetpu_performance_mode" graph annotation.
    pub performance_mode: Option<&'static CStr>,
    /// "tpu_priority" and "enable_qos_boost" graph annotations (the vendor
    /// library's own keys).
    pub priority: Option<&'static CStr>,
    pub qos_boost: bool,
}

impl Default for TpuOptions {
    fn default() -> Self {
        TpuOptions {
            cache_policy: None,
            pin: false,
            dmabuf_load: true,
            performance_mode: None,
            priority: None,
            qos_boost: false,
        }
    }
}

/// A model loaded on the TPU, with its input and output buffers.
pub struct Tpu {
    api: Api,
    _code: Vec<u8>,
    ic: P,
    input: *mut AHardwareBuffer,
    in_size: usize,
    outputs: Vec<(*mut AHardwareBuffer, usize)>,
}

// SAFETY: used from one thread at a time (the frame thread).
unsafe impl Send for Tpu {}

impl Drop for Tpu {
    fn drop(&mut self) {
        // SAFETY: buffers allocated in `create` (the TPU context lives on
        // with the process, as in the C version).
        unsafe {
            AHardwareBuffer_release(self.input);
            for &(b, _) in &self.outputs {
                AHardwareBuffer_release(b);
            }
        }
    }
}

const OUT_NAMES: [&CStr; 8] = [
    c"out0", c"out1", c"out2", c"out3", c"out4", c"out5", c"out6", c"out7",
];

impl Tpu {
    /// `model`: a .tflite (starting "TFL3" at byte 4) to compile here (the
    /// vendor service only allows that to its own apps and the shell), or
    /// TPU code compiled beforehand; `out_sizes`: bytes of each output in
    /// the compiled program's order.
    pub fn create(
        model: &[u8],
        in_size: usize,
        out_sizes: &[usize],
        options: TpuOptions,
    ) -> Result<Tpu, String> {
        let api = load()?;
        // SAFETY: the vendor API as declared in sb_api.h; buffers and
        // strings outlive the calls that use them.
        unsafe {
            let code: Vec<u8> = if model.len() > 8 && &model[4..8] == b"TFL3" {
                let mut compiler = std::ptr::null_mut();
                ok((api.compiler_create)(&mut compiler), "compiler")?;
                let (mut code, mut sizes, mut count, mut err) = (
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    0usize,
                    std::ptr::null_mut(),
                );
                let s = (api.compile)(
                    compiler,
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
                    return Err(format!("compile failed ({s}): {msg}"));
                }
                let bytes = std::slice::from_raw_parts(*code as *const u8, *sizes).to_vec();
                bevy::log::info!("EdgeTpuDirect: compiled: {} bytes of TPU code", bytes.len());
                bytes
            } else {
                model.to_vec()
            };
            ok((api.init)(), "thrInitialize")?;
            let ctx = (api.context_create)();
            if ctx.is_null() {
                return Err("no TPU context".into());
            }
            (api.set_attr)(ctx, c"edgetpu_use_tpu_tachyon".as_ptr(), c"1".as_ptr());
            if options.dmabuf_load {
                (api.set_attr)(
                    ctx,
                    c"sq_container_load_method".as_ptr(),
                    c"dmabuf".as_ptr(),
                );
            }
            let mut sq = 0;
            ok(
                (api.load_sq)(
                    ctx,
                    2, /* ML model */
                    code.as_ptr() as *const c_void,
                    code.len(),
                    &mut sq,
                ),
                "load",
            )?;
            if options.pin {
                ok((api.pin_sq)(ctx, sq), "pin")?;
            }
            let graph = (api.graph_create)(ctx);
            ok((api.add_node)(graph, c"0".as_ptr(), 2 /* NPU */), "node")?;
            ok((api.add_edge)(graph, c"in0".as_ptr(), 1), "input edge")?;
            ok(
                (api.connect_in)(graph, c"0".as_ptr(), c"in0".as_ptr()),
                "connect input",
            )?;
            ok((api.set_in)(graph, c"in0".as_ptr()), "set input")?;
            for name in OUT_NAMES.iter().take(out_sizes.len()) {
                ok((api.add_edge)(graph, name.as_ptr(), 1), "output edge")?;
                ok(
                    (api.connect_out)(graph, c"0".as_ptr(), name.as_ptr()),
                    "connect output",
                )?;
                ok((api.set_out)(graph, name.as_ptr()), "set output")?;
            }
            let annotate = |key: &CStr, value: &CStr| {
                let s = (api.annotate_graph)(graph, key.as_ptr(), value.as_ptr());
                bevy::log::info!(
                    "EdgeTpuDirect: {}={}: {}",
                    key.to_string_lossy(),
                    value.to_string_lossy(),
                    if s == 0 { "accepted" } else { "refused" }
                );
            };
            if let Some(mode) = options.performance_mode {
                annotate(c"edgetpu_performance_mode", mode);
            }
            if let Some(p) = options.priority {
                annotate(c"tpu_priority", p);
            }
            if options.qos_boost {
                annotate(c"enable_qos_boost", c"1");
            }
            if let Some(policy) = options.cache_policy {
                for name in std::iter::once(&c"in0").chain(OUT_NAMES.iter().take(out_sizes.len())) {
                    ok(
                        (api.annotate_edge)(
                            graph,
                            name.as_ptr(),
                            c"cache_policy".as_ptr(),
                            policy.as_ptr(),
                        ),
                        "cache policy",
                    )?;
                }
            }
            ok(
                (api.assign)(graph, c"0".as_ptr(), sq, std::ptr::null()),
                "assign",
            )?;
            let input = blob(in_size)?;
            let mut h = 0;
            ok(
                (api.register_buffer)(ctx, 1 /* AHardwareBuffer */, input as P, 0, &mut h),
                "register input",
            )?;
            let ic = (api.invocation_get)(graph, ctx);
            if ic.is_null() {
                return Err("no invocation context".into());
            }
            ok((api.attach)(ic, ctx, c"in0".as_ptr(), h), "attach input")?;
            let mut outputs = Vec::new();
            for (name, &size) in OUT_NAMES.iter().zip(out_sizes) {
                let b = blob(size)?;
                ok(
                    (api.register_buffer)(ctx, 1, b as P, 0, &mut h),
                    "register output",
                )?;
                ok((api.attach)(ic, ctx, name.as_ptr(), h), "attach output")?;
                outputs.push((b, size));
            }
            ok((api.prepare)(ic, false), "prepare")?;
            Ok(Tpu {
                api,
                _code: code,
                ic,
                input,
                in_size,
                outputs,
            })
        }
    }

    /// Runs the model on what the input buffer holds.
    fn invoke(&mut self) -> bool {
        // SAFETY: a prepared invocation context.
        unsafe { (self.api.invoke)(self.ic) == 0 && (self.api.wait)(self.ic) == 0 }
    }

    /// Copies `input` in, runs once, copies the outputs out (the first
    /// probe's way: kept to compare with the in-place engine).
    pub fn run_with_copies(&mut self, input: &[u8], outputs: &mut [Vec<u8>]) -> bool {
        let Some(p) = lock(self.input, CPU_WRITE_OFTEN) else {
            return false;
        };
        // SAFETY: the locked input buffer holds in_size bytes.
        unsafe { std::ptr::copy_nonoverlapping(input.as_ptr(), p, self.in_size.min(input.len())) };
        unlock(self.input);
        if !self.invoke() {
            return false;
        }
        for (&(b, size), out) in self.outputs.iter().zip(outputs.iter_mut()) {
            let Some(p) = lock(b, CPU_READ_OFTEN) else {
                return false;
            };
            out.resize(size, 0);
            // SAFETY: the locked output buffer holds `size` bytes.
            unsafe { std::ptr::copy_nonoverlapping(p, out.as_mut_ptr(), size) };
            unlock(b);
        }
        true
    }

    /// Calls `f` with the outputs as floats, read in place (locked).
    fn with_outputs<R>(&self, f: impl FnOnce(&[&[f32]]) -> R) -> Option<R> {
        let mut locked = Vec::with_capacity(self.outputs.len());
        let mut views: Vec<&[f32]> = Vec::with_capacity(self.outputs.len());
        for &(b, size) in &self.outputs {
            match lock(b, CPU_READ_OFTEN) {
                Some(p) => {
                    locked.push(b);
                    // SAFETY: locked, `size` bytes, AHardwareBuffer memory is
                    // page-aligned (so f32-aligned); unlocked below after `f`.
                    views.push(unsafe { std::slice::from_raw_parts(p as *const f32, size / 4) });
                }
                None => {
                    locked.iter().for_each(|&b| unlock(b));
                    return None;
                }
            }
        }
        let r = f(&views);
        drop(views);
        locked.iter().for_each(|&b| unlock(b));
        Some(r)
    }
}

/// The LiteRT MoveNet model's input (512x288 RGBA) and its outputs in the
/// compiled program's order: regression (pooled 2x), centre, offsets,
/// keypoint heatmap (float32 NHWC on a 128x72 grid).
pub const IN_W: usize = 512;
pub const IN_H: usize = 288;
pub const OUT_SIZES: [usize; 4] = [
    36 * 64 * 34 * 4,
    72 * 128 * 4,
    72 * 128 * 34 * 4,
    72 * 128 * 17 * 4,
];
const REGRESS: usize = 0;
const CENTER: usize = 1;
const OFFSET: usize = 2;
const HEATMAP: usize = 3;

/// Largest accepted difference from the CPU in the centre and keypoint
/// logits, and the frames timed per candidate (as litert.rs choose).
const MAX_LOGIT_DIFF: f32 = 1.0;
const TRIAL_FRAMES: usize = 10;

/// What runs MoveNet on a phone without a Qualcomm NPU.
pub enum Choice {
    LiteRt(LiteRtEngine),
    EdgeTpu(TpuEngine),
}

/// Times `process` on the probe frame (after a warm-up), ms per frame.
fn time_frames(mut f: impl FnMut() -> bool) -> Option<f64> {
    if !f() {
        return None;
    }
    let t0 = Instant::now();
    for _ in 0..TRIAL_FRAMES {
        f();
    }
    Some(t0.elapsed().as_secs_f64() * 1e3 / TRIAL_FRAMES as f64)
}

/// LiteRT's pick (`lite`, from litert::choose: its NPU route first, else
/// NNAPI or the GPU) when it has one, else the TPU code the APK carries for
/// this chip. On the Pixel 9a the NPU route warmed the phone about half as
/// fast as NNAPI for ~1 ms more per frame, and this direct route alike but
/// on an undocumented library: it is the backstop, not
/// a race. `forced` (`--es litert ...`): "edgetpu" takes the TPU code, any
/// other accelerator keeps LiteRT's.
pub fn race(model: &[u8], lite: Option<LiteRtEngine>, forced: &str) -> Result<Choice, String> {
    if !forced.is_empty() && forced != "edgetpu" {
        return lite
            .map(Choice::LiteRt)
            .ok_or_else(|| "no LiteRT engine".into());
    }
    if forced.is_empty() {
        if let Some(l) = lite {
            bevy::log::info!(
                "LiteRtEngines: using {} (the direct TPU route stays the backstop)",
                l.accelerator
            );
            return Ok(Choice::LiteRt(l));
        }
    }
    let tpu = (|| -> Result<(TpuEngine, f64, f32), String> {
        let (code, name) = TpuEngine::code_for_this_phone("movenet_heads_512x288.tflite")
            .ok_or("no TPU code for this chip in the APK")?;
        // `--es tpumode N`: the TPU's performance mode (TpuOptions).
        let performance_mode = crate::platform::host::string("tpumode")
            .and_then(|m| std::ffi::CString::new(m).ok())
            .map(|m| &*Box::leak(m.into_boxed_c_str()));
        let mut engine = TpuEngine::new(
            &code,
            TpuOptions {
                performance_mode,
                ..TpuOptions::default()
            },
        )
        .map_err(|e| format!("{name}: {e}"))?;
        let (probe, w, h) = probe_image();
        let mut cpu = LiteRtEngine::new(model.to_vec(), "cpu")?;
        cpu.process(&probe, w, h, w * 4, 0, 4)
            .ok_or("the CPU reference failed")?;
        engine
            .process(&probe, w, h, w * 4, 0, 4)
            .ok_or("no result")?;
        let diff = engine.max_logit_diff(cpu.heads());
        if diff > MAX_LOGIT_DIFF {
            return Err(format!(
                "{name}: wrong results (logits off by {diff:.2}): code for another TPU version?"
            ));
        }
        let ms = time_frames(|| engine.process(&probe, w, h, w * 4, 0, 4).is_some())
            .ok_or("no result")?;
        engine.take_stats();
        Ok((engine, ms, diff))
    })();
    match (tpu, lite) {
        (Ok((engine, tpu_ms, diff)), lite) => {
            bevy::log::info!(
                "LiteRtEngines: edgetpu: {tpu_ms:.1} ms/frame (logits within {diff:.2} of the CPU)"
            );
            if let Some(mut l) = lite {
                let (probe, w, h) = probe_image();
                let lite_ms = time_frames(|| l.process(&probe, w, h, w * 4, 0, 4).is_some())
                    .unwrap_or(f64::INFINITY);
                l.take_stats();
                if forced.is_empty() && lite_ms <= tpu_ms {
                    bevy::log::info!(
                        "LiteRtEngines: using {} ({lite_ms:.1} ms/frame; edgetpu {tpu_ms:.1})",
                        l.accelerator
                    );
                    return Ok(Choice::LiteRt(l));
                }
                bevy::log::info!(
                    "LiteRtEngines: using edgetpu ({tpu_ms:.1} ms/frame; {} {lite_ms:.1})",
                    l.accelerator
                );
            } else {
                bevy::log::info!("LiteRtEngines: using edgetpu ({tpu_ms:.1} ms/frame)");
            }
            Ok(Choice::EdgeTpu(engine))
        }
        (Err(e), Some(l)) => {
            if !forced.is_empty() {
                return Err(format!("edgetpu: {e}"));
            }
            bevy::log::info!("LiteRtEngines: edgetpu: not used ({e})");
            Ok(Choice::LiteRt(l))
        }
        (Err(e), None) => Err(format!("edgetpu: {e}")),
    }
}

/// MoveNet on the TPU without NNAPI, run in place.
pub struct TpuEngine {
    tpu: Tpu,
    decoder: FloatDecoder,
    rows: Vec<u16>,
    compact: Vec<u8>,
    draw_ns: u64,
    run_ns: u64,
    read_ns: u64,
    decode_ns: u64,
    frames: u64,
}

impl TpuEngine {
    pub fn new(code: &[u8], options: TpuOptions) -> Result<TpuEngine, String> {
        let tpu = Tpu::create(code, IN_W * IN_H * 4, &OUT_SIZES, options)?;
        let decoder = FloatDecoder::new((128, 72), (64, 36))?;
        Ok(TpuEngine {
            tpu,
            decoder,
            rows: Vec::new(),
            compact: Vec::new(),
            draw_ns: 0,
            run_ns: 0,
            read_ns: 0,
            decode_ns: 0,
            frames: 0,
        })
    }

    /// The TPU code the APK carries for this phone's chip (assets
    /// edgetpu/<model>_<soc>.bin), if any.
    pub fn code_for_this_phone(model: &str) -> Option<(Vec<u8>, String)> {
        let soc = crate::platform::device::soc_model()?;
        let name = format!(
            "edgetpu/{}_{}.bin",
            model.trim_end_matches(".tflite"),
            soc.to_lowercase().replace(' ', "_")
        );
        super::load_model(&name).ok().map(|code| (code, name))
    }

    /// Up to `max_poses` people in an RGBA frame (as LiteRtEngine::process).
    pub fn process(
        &mut self,
        rgba: &[u8],
        w: usize,
        h: usize,
        stride: usize,
        rotation: u32,
        max_poses: usize,
    ) -> Option<Vec<[f32; POSE_FLOATS]>> {
        if rotation != 0 && rotation != 180 || w * 4 != IN_W * 5 || h * 4 != IN_H * 5 {
            return None;
        }
        let t0 = Instant::now();
        let src: &[u8] = if stride == w * 4 {
            rgba.get(..w * h * 4)?
        } else {
            self.compact.resize(w * h * 4, 0);
            for y in 0..h {
                self.compact[y * w * 4..(y + 1) * w * 4]
                    .copy_from_slice(rgba.get(y * stride..y * stride + w * 4)?);
            }
            &self.compact
        };
        // The frame goes straight into the TPU's input buffer.
        let p = lock(self.tpu.input, CPU_WRITE_OFTEN)?;
        // SAFETY: the locked input buffer holds IN_W * IN_H * 4 bytes.
        let dst = unsafe { std::slice::from_raw_parts_mut(p, IN_W * IN_H * 4) };
        let fits = downscale_4_5(src, w, h, dst, rotation == 180, &mut self.rows);
        unlock(self.tpu.input);
        if !fits {
            return None;
        }
        let t1 = Instant::now();
        if !self.tpu.invoke() {
            bevy::log::warn!("edgetpu: inference failed");
            return None;
        }
        let t2 = Instant::now();
        let decoder = self.decoder;
        let mut t3 = t2;
        let aspect = w as f32 / h as f32;
        let poses = self.tpu.with_outputs(|o| {
            t3 = Instant::now();
            decoder.decode(
                &FloatHeads {
                    center: o[CENTER],
                    heatmap: o[HEATMAP],
                    offset: o[OFFSET],
                    regress: o[REGRESS],
                },
                max_poses,
                aspect,
            )
        })?;
        self.draw_ns += (t1 - t0).as_nanos() as u64;
        self.run_ns += (t2 - t1).as_nanos() as u64;
        self.read_ns += (t3 - t2).as_nanos() as u64;
        self.decode_ns += t3.elapsed().as_nanos() as u64;
        self.frames += 1;
        Some(poses)
    }

    /// Largest difference from the CPU engine's centre and keypoint logits
    /// (`cpu`: its heads as LiteRtEngine::heads orders them).
    pub fn max_logit_diff(&self, cpu: [&[f32]; 4]) -> f32 {
        self.tpu
            .with_outputs(|o| {
                o[CENTER]
                    .iter()
                    .zip(cpu[0])
                    .chain(o[HEATMAP].iter().zip(cpu[1]))
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0, f32::max)
            })
            .unwrap_or(f32::INFINITY)
    }

    /// Each output against the CPU's (the probe's report).
    pub fn diffs(&self, cpu: [&[f32]; 4]) -> Vec<(f32, f32)> {
        // CPU order: centre, heatmap, offsets, regression.
        let to_cpu = [3usize, 0, 2, 1];
        self.tpu
            .with_outputs(|o| {
                o.iter()
                    .enumerate()
                    .map(|(i, v)| {
                        let r = cpu[to_cpu[i]];
                        (
                            v.iter()
                                .zip(r)
                                .map(|(a, b)| (a - b).abs())
                                .fold(0.0f32, f32::max),
                            r.iter().map(|x| x.abs()).fold(0.0f32, f32::max),
                        )
                    })
                    .collect()
            })
            .unwrap_or_default()
    }

    pub fn tpu(&mut self) -> &mut Tpu {
        &mut self.tpu
    }

    pub fn take_stats(&mut self) -> String {
        let f = self.frames.max(1) as f64;
        let s = format!(
            "edgetpu: draw {:.1} run {:.1} read {:.2} decode {:.1} ms/frame",
            self.draw_ns as f64 / 1e6 / f,
            self.run_ns as f64 / 1e6 / f,
            self.read_ns as f64 / 1e6 / f,
            self.decode_ns as f64 / 1e6 / f
        );
        self.draw_ns = 0;
        self.run_ns = 0;
        self.read_ns = 0;
        self.decode_ns = 0;
        self.frames = 0;
        s
    }
}
