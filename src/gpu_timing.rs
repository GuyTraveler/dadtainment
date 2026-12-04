//! GPU time per render pass: Bevy's render diagnostics (timestamp queries
//! where the GPU has them; the 3D and 2D single passes and the bloom
//! record spans too), averaged and logged every 10 s as "gpu passes". The
//! heat work's tool for finding where a phone's GPU time goes. On in
//! profile builds (`--features profile`),
//! and on the desktop with `DAD_GPU_PASSES` (no tracing build needed).

use std::fmt::Write as _;

use bevy::prelude::*;

pub struct GpuTimingPlugin;

impl Plugin for GpuTimingPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(bevy::render::diagnostic::RenderDiagnosticsPlugin)
            .add_systems(Last, report_gpu);
    }
}

/// Whether this build or run asks for the timings.
pub fn wanted() -> bool {
    cfg!(feature = "profile")
        || (cfg!(not(target_os = "android")) && std::env::var_os("DAD_GPU_PASSES").is_some())
}

fn report_gpu(
    store: Res<bevy::diagnostic::DiagnosticsStore>,
    time: Res<Time<Real>>,
    mut since: Local<f32>,
) {
    *since += time.delta_secs();
    if *since < 10.0 {
        return;
    }
    *since = 0.0;
    let mut rows: Vec<(String, f64)> = store
        .iter()
        .filter(|d| d.path().as_str().ends_with("elapsed_gpu"))
        .filter_map(|d| {
            d.average().map(|a| {
                (
                    d.path()
                        .as_str()
                        .trim_end_matches("/elapsed_gpu")
                        .to_string(),
                    a,
                )
            })
        })
        .collect();
    if rows.is_empty() {
        info!("gpu passes: no GPU timestamps on this device");
        return;
    }
    rows.sort_by(|a, b| b.1.total_cmp(&a.1));
    let total: f64 = rows.iter().map(|r| r.1).sum();
    let mut out = format!("gpu passes (ms, mean over recent frames; sum {total:.2}):");
    for (name, ms) in rows.iter().take(24) {
        let _ = write!(out, "\n  {ms:7.3}  {name}");
    }
    info!("{out}");
}

/// What the graphics adapter supports, logged once at start-up ("gpu:"
/// lines): to judge GPU-side work such as FP16 shaders per device. Read
/// only: nothing is requested, and a missing value is just left out.
pub struct GpuInfoPlugin;

impl Plugin for GpuInfoPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Update, log_gpu_info);
    }
}

fn log_gpu_info(
    adapter: Option<Res<bevy::render::renderer::RenderAdapter>>,
    info: Option<Res<bevy::render::renderer::RenderAdapterInfo>>,
    device: Option<Res<bevy::render::renderer::RenderDevice>>,
    mut done: Local<bool>,
) {
    use bevy::render::render_resource::WgpuFeatures as F;
    if *done {
        return;
    }
    let Some(adapter) = adapter else { return };
    *done = true;
    if let Some(i) = info.as_ref() {
        info!(
            "gpu: {} ({:?}, {:?}), driver {:?} {:?}",
            i.name, i.backend, i.device_type, i.driver, i.driver_info
        );
    }
    let features = adapter.features();
    let enabled = device.as_ref().map(|d| d.features());
    let flag = |f: F| match (features.contains(f), enabled.map(|e| e.contains(f))) {
        (false, _) => "no",
        (true, Some(true)) => "yes (enabled)",
        (true, _) => "yes",
    };
    // SHADER_F16 also stands for 16-bit storage: on Vulkan wgpu reports it
    // only with shaderFloat16 and 16-bit storage / uniform buffer access.
    info!(
        "gpu: shader-f16 {}, shader-i16 {}, shader-int64 {}, timestamps {}, timestamps-in-passes {}, astc {}, astc-hdr {}, rg11b10-renderable {}, push-constants {}, multiview {}",
        flag(F::SHADER_F16),
        flag(F::SHADER_I16),
        flag(F::SHADER_INT64),
        flag(F::TIMESTAMP_QUERY),
        flag(F::TIMESTAMP_QUERY_INSIDE_PASSES),
        flag(F::TEXTURE_COMPRESSION_ASTC),
        flag(F::TEXTURE_COMPRESSION_ASTC_HDR),
        flag(F::RG11B10UFLOAT_RENDERABLE),
        flag(F::PUSH_CONSTANTS),
        flag(F::MULTIVIEW),
    );
    let l = adapter.limits();
    info!(
        "gpu: limits: texture 2d {}, bind groups {}, storage buffers/stage {}, storage buffer {} MB, uniform buffer {} KB, workgroup storage {} KB, invocations/workgroup {}, push constants {} B, vertex attributes {}",
        l.max_texture_dimension_2d,
        l.max_bind_groups,
        l.max_storage_buffers_per_shader_stage,
        l.max_storage_buffer_binding_size / (1 << 20),
        l.max_uniform_buffer_binding_size / 1024,
        l.max_compute_workgroup_storage_size / 1024,
        l.max_compute_invocations_per_workgroup,
        l.max_push_constant_size,
        l.max_vertex_attributes,
    );
    info!("gpu: all adapter features: {features:?}");
    #[cfg(any(windows, target_os = "android", target_os = "linux"))]
    if info
        .as_ref()
        .is_some_and(|i| i.backend == wgpu::Backend::Vulkan)
    {
        log_vulkan_extensions(&adapter);
    }
}

/// On Vulkan: the API version and whether a few extensions are there
/// (variable-rate shading, 16-bit arithmetic and storage, density maps).
/// Read only, through wgpu's raw adapter (None on any other backend).
#[cfg(any(windows, target_os = "android", target_os = "linux"))]
fn log_vulkan_extensions(adapter: &bevy::render::renderer::RenderAdapter) {
    const EXTENSIONS: [&std::ffi::CStr; 5] = [
        c"VK_KHR_fragment_shading_rate",
        c"VK_EXT_fragment_density_map",
        c"VK_KHR_shader_float16_int8",
        c"VK_KHR_16bit_storage",
        c"VK_KHR_8bit_storage",
    ];
    // SAFETY: the raw adapter is only read inside the callback (its
    // properties, queried at start-up); nothing is created or destroyed.
    let line = unsafe {
        adapter.as_hal::<wgpu::hal::api::Vulkan, _, _>(|raw| {
            raw.map(|raw| {
                let caps = raw.physical_device_capabilities();
                let v = caps.properties().api_version;
                let mut out = format!(
                    "gpu: vulkan {}.{}.{}",
                    (v >> 22) & 0x7f,
                    (v >> 12) & 0x3ff,
                    v & 0xfff
                );
                for ext in EXTENSIONS {
                    let _ = write!(
                        out,
                        ", {} {}",
                        ext.to_string_lossy(),
                        if caps.supports_extension(ext) {
                            "yes"
                        } else {
                            "no"
                        }
                    );
                }
                out
            })
        })
    };
    if let Some(line) = line {
        info!("{line}");
    }
}
