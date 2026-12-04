#![allow(non_snake_case)]
//! libQnnDspSignedPd.so: a QNN backend library for ONNX Runtime's
//! `backend_path` that is libQnnDsp.so with one backend config added to
//! every QnnBackend_create: QnnDspBackend_CustomConfig_t
//! { option: QNN_DSP_BACKEND_CONFIG_OPTION_USE_SIGNED_PROCESS_DOMAIN (2),
//! useSignedProcessDomain: true } (QAIRT docs, QnnDspBackend.h). It uses
//! only QNN's public C API (QnnInterface_getProviders); libQnnDsp.so is
//! loaded unchanged. `QNN_DSP_ARCH=66` also sets QNN_DSP_BACKEND_CONFIG_OPTION_ARCH.

use std::ffi::{c_char, c_void};
use std::sync::OnceLock;

unsafe extern "C" {
    fn dlopen(name: *const c_char, flags: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
}

type GetProviders = unsafe extern "C" fn(*mut *const *const c_void, *mut u32) -> u64;
type BackendCreate =
    unsafe extern "C" fn(*mut c_void, *const *const BackendConfig, *mut *mut c_void) -> u64;

/// QnnBackend_Config_t: option, then a union whose first member is the
/// custom config pointer.
#[repr(C)]
pub struct BackendConfig {
    option: u32,
    custom: *const c_void,
}

/// QnnDspBackend_CustomConfig_t: option, then a 4-byte union.
#[repr(C)]
struct DspCustom {
    option: u32,
    value: u32,
}

/// QnnInterface_t: backendId (u32), providerName (ptr), apiVersion (two
/// Qnn_Version_t of three u32), then the function table, whose second entry
/// is backendCreate.
const TABLE: usize = 40;
const BACKEND_CREATE: usize = TABLE + 8;
/// Bytes copied per provider: the header and 71 function pointers (QNN 2.4x).
const COPY: usize = TABLE + 71 * 8;

struct Shim {
    real_create: BackendCreate,
    providers: Vec<Box<[u8; COPY]>>,
    list: Vec<*const c_void>,
}
unsafe impl Send for Shim {}
unsafe impl Sync for Shim {}

static SHIM: OnceLock<Option<Shim>> = OnceLock::new();
static SIGNED: DspCustom = DspCustom {
    option: 2,
    value: 1,
};
static ARCH: DspCustom = DspCustom {
    option: 3,
    value: 66,
};

unsafe extern "C" fn backend_create(
    log: *mut c_void,
    config: *const *const BackendConfig,
    backend: *mut *mut c_void,
) -> u64 {
    let shim = SHIM.get().and_then(|s| s.as_ref()).expect("shim");
    let signed = BackendConfig {
        option: 0,
        custom: (&SIGNED as *const DspCustom).cast(),
    };
    let arch = BackendConfig {
        option: 0,
        custom: (&ARCH as *const DspCustom).cast(),
    };
    let mut list: Vec<*const BackendConfig> = Vec::new();
    // SAFETY: a NULL-terminated array from the caller (or NULL).
    unsafe {
        if !config.is_null() {
            let mut p = config;
            while !(*p).is_null() {
                list.push(*p);
                p = p.add(1);
            }
        }
    }
    list.push(&signed);
    if std::env::var("QNN_DSP_ARCH").is_ok_and(|a| a == "66") {
        list.push(&arch);
    }
    list.push(std::ptr::null());
    let r = unsafe { (shim.real_create)(log, list.as_ptr(), backend) };
    eprintln!("QnnDspSignedPd: QnnBackend_create with a signed process domain -> {r:#x}");
    r
}

fn load() -> Option<Shim> {
    // SAFETY: QNN's public entry point; the provider structs are copied
    // (not modified) and only the backendCreate pointer of the copy changes.
    unsafe {
        let lib = dlopen(c"libQnnDsp.so".as_ptr(), 2);
        if lib.is_null() {
            return None;
        }
        let f = dlsym(lib, c"QnnInterface_getProviders".as_ptr());
        if f.is_null() {
            return None;
        }
        let get: GetProviders = std::mem::transmute(f);
        let mut list: *const *const c_void = std::ptr::null();
        let mut n = 0u32;
        if get(&mut list, &mut n) != 0 || list.is_null() {
            return None;
        }
        let mut providers = Vec::new();
        let mut real_create = None;
        for i in 0..n as usize {
            let src = *list.add(i) as *const u8;
            let mut copy = Box::new([0u8; COPY]);
            std::ptr::copy_nonoverlapping(src, copy.as_mut_ptr(), COPY);
            let create: BackendCreate = std::mem::transmute(std::ptr::read_unaligned(
                copy.as_ptr().add(BACKEND_CREATE) as *const usize,
            ));
            real_create.get_or_insert(create);
            let ours = backend_create as BackendCreate as usize;
            std::ptr::write_unaligned(copy.as_mut_ptr().add(BACKEND_CREATE) as *mut usize, ours);
            providers.push(copy);
        }
        let list = providers
            .iter()
            .map(|p| p.as_ptr() as *const c_void)
            .collect();
        Some(Shim {
            real_create: real_create?,
            providers,
            list,
        })
    }
}

/// QnnInterface_getProviders, as libQnnDsp.so's with backendCreate wrapped.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn QnnInterface_getProviders(
    list: *mut *const *const c_void,
    n: *mut u32,
) -> u64 {
    match SHIM.get_or_init(load) {
        Some(s) => unsafe {
            let _ = &s.providers;
            *list = s.list.as_ptr();
            *n = s.list.len() as u32;
            0
        },
        None => 1,
    }
}
