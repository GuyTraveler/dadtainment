//! The Hexagon DSP of the Snapdragon 855/865 (Hexagon v66; Galaxy S10, S20
//! FE, ...) through TensorFlow's Hexagon delegate: LiteRT's interpreter hands an 8-bit MoveNet model to
//! libtensorflowlite_hexagon_jni.so (tensorflow-lite-hexagon, Apache-2.0),
//! whose libhexagon_interface.so runs it on the compute DSP with Qualcomm's
//! signed libhexagon_nn_skel_v66.so (a signed process domain: these phones
//! refuse the unsigned one QNN's DSP backend needs).
//!
//! Only the universal build carries the delegate, and the DSP library only
//! where a local copy was packaged (app/src/hexagon-local, Qualcomm's PKLA);
//! without either, `delegate` returns None and the choice moves on.

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::sync::OnceLock;

/// The 8-bit model (tools/hexagon/build_model.sh), in the universal build's assets.
pub const MODEL: &str = "movenet_heads_512x288.hexagon.tflite";

/// SoCs with a Hexagon v66 compute DSP the delegate supports.
pub fn wanted() -> bool {
    #[cfg(target_os = "android")]
    {
        let soc = crate::platform::device::soc_model().unwrap_or_default();
        matches!(
            soc.as_str(),
            "SM8150" | "SM8150P" | "SM8250" | "SM8250P" | "SM8250-AB" | "SM8250-AC"
        )
    }
    #[cfg(not(target_os = "android"))]
    false
}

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

type P = *mut c_void;

struct Lib {
    create: unsafe extern "C" fn(*const [u8; 256]) -> P,
    delete: unsafe extern "C" fn(P),
    defaults: unsafe extern "C" fn() -> [u8; 256],
}

// SAFETY: function pointers into a library that stays loaded.
unsafe impl Send for Lib {}
unsafe impl Sync for Lib {}

/// The delegate library, initialised once (TfLiteHexagonInitWithPath with
/// the folder it was loaded from: the app's native library folder, where
/// the DSP library is too).
fn lib() -> Option<&'static Lib> {
    static LIB: OnceLock<Option<Lib>> = OnceLock::new();
    LIB.get_or_init(|| {
        // SAFETY: dlopen/dlsym of TensorFlow's Hexagon delegate C API
        // (hexagon_delegate.h); TfLiteHexagonDelegateOptions fits in 256 bytes.
        unsafe {
            let h = dlopen(c"libtensorflowlite_hexagon_jni.so".as_ptr(), 2);
            if h.is_null() {
                return None;
            }
            let sym = |name: &CStr| -> Option<P> {
                Some(dlsym(h, name.as_ptr())).filter(|p| !p.is_null())
            };
            let init = sym(c"TfLiteHexagonInitWithPath")?;
            let mut info = DlInfo {
                fname: std::ptr::null(),
                fbase: std::ptr::null_mut(),
                sname: std::ptr::null(),
                saddr: std::ptr::null_mut(),
            };
            if dladdr(init, &mut info) == 0 || info.fname.is_null() {
                return None;
            }
            let path = CStr::from_ptr(info.fname).to_string_lossy().into_owned();
            let dir = std::path::Path::new(&path).parent()?.to_path_buf();
            // Qualcomm's signed DSP library must be in this build. The phone's
            // own copy can't stand in (tried on the S20 FE 5G, 2026-11-12):
            // its /vendor/lib/rfsa/adsp/libhexagon_nn_skel.so is an older
            // hexagon_nn under the generic name, the delegate's interface
            // asks for libhexagon_nn_skel_v66.so of its own version, and
            // the app may not read the vendor DSP folder (SELinux).
            if !dir.join("libhexagon_nn_skel_v66.so").exists() {
                bevy::log::info!("hexagon: no DSP library in this build");
                return None;
            }
            let init: unsafe extern "C" fn(*const c_char) = std::mem::transmute(init);
            let dir_c = CString::new(dir.to_string_lossy().as_bytes()).ok()?;
            init(dir_c.as_ptr());
            Some(Lib {
                create: std::mem::transmute(sym(c"TfLiteHexagonDelegateCreate")?),
                delete: std::mem::transmute(sym(c"TfLiteHexagonDelegateDelete")?),
                defaults: std::mem::transmute(sym(c"TfLiteHexagonDelegateOptionsDefault")?),
            })
        }
    })
    .as_ref()
}

/// A Hexagon delegate and its destructor, or None (no delegate, no DSP
/// library, or the DSP refused: TfLiteHexagonDelegateCreate checks it).
pub fn delegate() -> Option<(P, unsafe extern "C" fn(P))> {
    let lib = lib()?;
    // SAFETY: the options as the library's defaults return them (high
    // performance, no debug output).
    unsafe {
        let mut o = (lib.defaults)();
        // TfLiteHexagonDelegateOptions.powersave_level (the second int):
        // 0 = the delegate's default, high performance; higher levels let
        // the DSP clock down (`--ei hexpowersave N`).
        #[cfg(target_os = "android")]
        if crate::platform::host::has("hexpowersave") {
            let level = crate::platform::host::int_or("hexpowersave", 0);
            o[4..8].copy_from_slice(&level.to_ne_bytes());
            bevy::log::info!("hexagon: powersave_level {level}");
        }
        let d = (lib.create)(&o);
        (!d.is_null()).then_some((d, lib.delete))
    }
}

/// Sets the DSP's power level while graphs run (hexagon_nn's own
/// `hexagon_nn_set_powersave_level` in libhexagon_interface.so; the delegate
/// sets it once at creation). False if the library or symbol is missing.
pub fn set_powersave(level: u32) -> bool {
    static SET: OnceLock<Option<unsafe extern "C" fn(u32) -> c_int>> = OnceLock::new();
    // SAFETY: hexagon_nn_interface.h: int hexagon_nn_set_powersave_level(unsigned int).
    let f = SET.get_or_init(|| unsafe {
        let h = dlopen(c"libhexagon_interface.so".as_ptr(), 2);
        let p = if h.is_null() {
            std::ptr::null_mut()
        } else {
            dlsym(h, c"hexagon_nn_set_powersave_level".as_ptr())
        };
        (!p.is_null()).then(|| std::mem::transmute::<P, unsafe extern "C" fn(u32) -> c_int>(p))
    });
    f.is_some_and(|f| unsafe { f(level) } == 0)
}
