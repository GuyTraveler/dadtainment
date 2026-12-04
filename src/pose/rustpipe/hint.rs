//! Android's performance hints (ADPF, Android 13+) for the frame thread.
//!
//! The camera's callback thread does each frame's CPU work (convert,
//! downscale, the NPU call, decode). Left alone, the scheduler keeps it on
//! the little cores, where that work took 2-4x longer than on the big ones;
//! a hint session reports each frame's duration against a target, and the
//! system moves or clocks the thread up only when the target is at risk.
//!
//! Looked up at run time (dlsym), so the app still loads on Android 11-12,
//! where there are no hints and nothing changes.

use std::ffi::c_void;

type GetManager = unsafe extern "C" fn() -> *mut c_void;
type CreateSession = unsafe extern "C" fn(*mut c_void, *const i32, usize, i64) -> *mut c_void;
type ReportActual = unsafe extern "C" fn(*mut c_void, i64) -> i32;

unsafe extern "C" {
    fn dlopen(name: *const std::ffi::c_char, flags: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const std::ffi::c_char) -> *mut c_void;
    fn gettid() -> i32;
}

const RTLD_NOW: i32 = 2;

pub struct Hint {
    session: *mut c_void,
    report: ReportActual,
}

// SAFETY: the session is only used from the thread that created it.
unsafe impl Send for Hint {}

impl Hint {
    /// A session for the calling thread with a per-frame target, or None
    /// where the system has no hints.
    pub fn for_this_thread(target_ns: i64) -> Option<Hint> {
        // SAFETY: symbol lookups in the system's libandroid; the function
        // types match the NDK's declarations (android/performance_hint.h).
        unsafe {
            let lib = dlopen(c"libandroid.so".as_ptr(), RTLD_NOW);
            if lib.is_null() {
                return None;
            }
            let sym = |name: &std::ffi::CStr| {
                let p = dlsym(lib, name.as_ptr());
                (!p.is_null()).then_some(p)
            };
            let get: GetManager = std::mem::transmute(sym(c"APerformanceHint_getManager")?);
            let create: CreateSession =
                std::mem::transmute(sym(c"APerformanceHint_createSession")?);
            let report: ReportActual =
                std::mem::transmute(sym(c"APerformanceHint_reportActualWorkDuration")?);
            let manager = get();
            if manager.is_null() {
                return None;
            }
            let tid = gettid();
            let session = create(manager, &tid, 1, target_ns);
            (!session.is_null()).then_some(Hint { session, report })
        }
    }

    /// How long this frame's work took.
    pub fn report(&self, actual_ns: i64) {
        // SAFETY: a live session from for_this_thread.
        unsafe {
            (self.report)(self.session, actual_ns.max(1));
        }
    }
}
