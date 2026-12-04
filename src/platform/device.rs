//! Which phones DadTainment supports (the Rust port of DeviceSupport.java;
//! docs/DEVICES.md): a wired TV output (Samsung DeX, Motorola Ready For,
//! Android 16 desktop mode on Pixels) and an AI accelerator we can use
//! (Snapdragon Hexagon NPUs via ONNX Runtime QNN; Google Tensor's TPU via
//! LiteRT's NPU path). install.sh applies
//! the same table before installing.

pub const SUPPORTED: u32 = 0;
pub const CONDITIONAL: u32 = 1;
pub const UNSUPPORTED: u32 = 2;

/// What the phone reports about itself.
pub struct Facts<'a> {
    pub sdk: u32,
    /// ro.soc.manufacturer / ro.soc.model (Android 12+; empty before).
    pub soc_maker: &'a str,
    pub soc_model: &'a str,
    pub dex: bool,
    pub ready_for: bool,
}

/// Snapdragon models with a Hexagon v66 DSP (855/865): tracking runs on it
/// through TensorFlow's Hexagon delegate in the universal build, but only
/// where that build carries Qualcomm's signed DSP library, which isn't
/// redistributable (it is under Qualcomm's PKLA licence); otherwise on the
/// GPU.
fn snapdragon_dsp(model: &str) -> Option<&'static str> {
    Some(match model {
        "SM8150" | "SM8150P" => "Snapdragon 855",
        "SM8250" | "SM8250P" | "SM8250-AB" | "SM8250-AC" => "Snapdragon 865",
        _ => return None,
    })
}

/// Snapdragon models with a Hexagon NPU we compile for (v68 and newer).
fn snapdragon(model: &str) -> Option<&'static str> {
    Some(match model {
        "SM8350" => "Snapdragon 888",
        "SM8450" => "Snapdragon 8 Gen 1",
        "SM8475" => "Snapdragon 8+ Gen 1",
        "SM8550" => "Snapdragon 8 Gen 2",
        "SM8650" => "Snapdragon 8 Gen 3",
        "SM8750" => "Snapdragon 8 Elite",
        "SM8850" => "Snapdragon 8 Elite Gen 5",
        _ => return None,
    })
}

/// The support level and the note shown on the home screen.
pub fn check(f: &Facts) -> (u32, String) {
    let (maker, model) = if f.sdk >= 31 {
        (f.soc_maker, f.soc_model)
    } else {
        ("", "")
    };
    if let Some(chip) = snapdragon_dsp(model) {
        let tv = if f.dex || f.ready_for {
            ""
        } else {
            " TV output needs a USB-C video (DisplayPort) connection on this phone."
        };
        return (
            CONDITIONAL,
            format!(
                "{chip}: tracking on its Hexagon DSP where this build includes Qualcomm's DSP library, else on the GPU (slower, warmer).{tv}"
            ),
        );
    }
    let chip = snapdragon(model);
    let pixel = maker.eq_ignore_ascii_case("google");
    if chip.is_none() && !pixel {
        return (
            UNSUPPORTED,
            format!(
                "This phone's chip ({maker} {model}) has no AI accelerator DadTainment can use: tracking runs on the GPU and may be slow or warm."
            ),
        );
    }
    if pixel {
        // Tracking on the TPU through LiteRT, with a model compiled for the
        // G4 (other Tensors: NNAPI or the GPU until theirs is compiled); TV
        // output from Android 16's desktop mode.
        let tensor = if model.is_empty() { "Tensor" } else { model };
        return match (model.contains("G4"), f.sdk >= 36) {
            (true, true) => (
                SUPPORTED,
                format!("Google {tensor} with Android desktop mode"),
            ),
            (true, false) => (
                CONDITIONAL,
                format!("Google {tensor}: TV output needs Android 16 desktop mode."),
            ),
            (false, _) => (
                CONDITIONAL,
                format!(
                    "Google {tensor}: no TPU model for this chip yet; tracking may run on the GPU and be slower or warmer."
                ),
            ),
        };
    }
    let chip = chip.unwrap_or_default();
    if f.dex || f.ready_for {
        return (
            SUPPORTED,
            format!(
                "{chip} with {}",
                if f.dex {
                    "Samsung DeX"
                } else {
                    "Motorola Ready For"
                }
            ),
        );
    }
    (
        CONDITIONAL,
        format!(
            "{chip}: supported chip; TV output needs a USB-C video (DisplayPort) connection on this phone."
        ),
    )
}

#[cfg(target_os = "android")]
pub use android::check_this_phone;

#[cfg(target_os = "android")]
mod android {
    use std::ffi::{CStr, c_char};

    use jni::JNIEnv;
    use jni::objects::{JObject, JValue};

    use super::{Facts, check};

    unsafe extern "C" {
        fn __system_property_get(name: *const c_char, value: *mut c_char) -> i32;
    }

    /// A system property ("" when unset).
    pub fn property(name: &CStr) -> String {
        let mut buf = [0 as c_char; 92]; // PROP_VALUE_MAX
        // SAFETY: bionic writes at most PROP_VALUE_MAX bytes, NUL-terminated.
        unsafe {
            __system_property_get(name.as_ptr(), buf.as_mut_ptr());
            CStr::from_ptr(buf.as_ptr()).to_string_lossy().into_owned()
        }
    }

    /// Whether a package is installed (PackageManager.getPackageInfo).
    fn installed(env: &mut JNIEnv, context: &JObject, package: &str) -> Option<bool> {
        let pm = env
            .call_method(
                context,
                "getPackageManager",
                "()Landroid/content/pm/PackageManager;",
                &[],
            )
            .ok()?
            .l()
            .ok()?;
        let name = env.new_string(package).ok()?;
        let found = env
            .call_method(
                &pm,
                "getPackageInfo",
                "(Ljava/lang/String;I)Landroid/content/pm/PackageInfo;",
                &[JValue::Object(&name), JValue::Int(0)],
            )
            .is_ok();
        // NameNotFoundException: not installed.
        if env.exception_check().unwrap_or(false) {
            let _ = env.exception_clear();
        }
        Some(found)
    }

    /// This phone's support level and note, or None if a check failed.
    pub fn check_this_phone(env: &mut JNIEnv, context: &JObject) -> Option<(u32, String)> {
        let sdk = property(c"ro.build.version.sdk").parse().unwrap_or(0);
        let maker = property(c"ro.soc.manufacturer");
        let model = property(c"ro.soc.model");
        let dex = installed(env, context, "com.sec.android.desktopmode.uiservice")?;
        let ready_for = installed(env, context, "com.motorola.mobiledesktop")?;
        Some(check(&Facts {
            sdk,
            soc_maker: &maker,
            soc_model: &model,
            dex,
            ready_for,
        }))
    }
}

#[cfg(target_os = "android")]
pub use android::property;

/// The chip's model (ro.soc.model, e.g. "Tensor G4"; None before Android 12).
#[cfg(target_os = "android")]
pub fn soc_model() -> Option<String> {
    Some(property(c"ro.soc.model")).filter(|m| !m.is_empty())
}

/// This phone's system build (ro.build.fingerprint): changes with every
/// system update, so choices made for its drivers can be keyed on it.
#[cfg(target_os = "android")]
pub fn build_fingerprint() -> String {
    property(c"ro.build.fingerprint")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_support_table() {
        let s21 = Facts {
            sdk: 36,
            soc_maker: "QTI",
            soc_model: "SM8350",
            dex: true,
            ready_for: false,
        };
        assert_eq!(
            check(&s21),
            (SUPPORTED, "Snapdragon 888 with Samsung DeX".to_string())
        );
        let pixel = Facts {
            sdk: 37,
            soc_maker: "Google",
            soc_model: "Tensor G4",
            dex: false,
            ready_for: false,
        };
        assert_eq!(
            check(&pixel),
            (
                SUPPORTED,
                "Google Tensor G4 with Android desktop mode".to_string()
            )
        );
        assert_eq!(check(&Facts { sdk: 35, ..pixel }).0, CONDITIONAL);
        assert_eq!(
            check(&Facts {
                soc_model: "Tensor G5",
                ..pixel
            })
            .0,
            CONDITIONAL
        );
        let other = Facts {
            sdk: 35,
            soc_maker: "Mediatek",
            soc_model: "MT6989",
            dex: false,
            ready_for: false,
        };
        assert_eq!(check(&other).0, UNSUPPORTED);
        let no_tv = Facts { dex: false, ..s21 };
        assert_eq!(check(&no_tv).0, CONDITIONAL);
        let s10e = Facts {
            sdk: 31,
            soc_maker: "QTI",
            soc_model: "SM8150",
            dex: true,
            ready_for: false,
        };
        assert_eq!(check(&s10e).0, CONDITIONAL);
        assert!(
            check(&s10e)
                .1
                .starts_with("Snapdragon 855: tracking on its Hexagon DSP")
        );
    }
}
