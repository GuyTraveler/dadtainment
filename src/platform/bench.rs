//! Benchmark modes instead of the game (ports of NpuBench and the EdgeTPU
//! probe, Java):
//!
//! - `--es npubench <model.onnx>` (`--es npumode burst|balanced|power_saver`,
//!   `--ei npuruns 300`): times a model on the Hexagon NPU through ONNX
//!   Runtime + QNN with CPU fallback disabled (a model that doesn't run
//!   entirely on the NPU fails loudly instead of being silently slow), and
//!   logs `NpuBench: RESULT <model> mode=... init=... avg=... median=...
//!   p95=...`.
//! - `--ez tpuprobe true` (`--es tpucode <file>` for code compiled
//!   beforehand): runs the LiteRT MoveNet model on Google Tensor's TPU
//!   directly (rustpipe/edgetpu.rs) and on the CPU, compares the heads and
//!   times 100 runs (tag EdgeTpuDirect).

/// Runs the benchmark the launch options ask for; true if one ran.
#[cfg(target_os = "android")]
pub fn run_if_asked() -> bool {
    use super::host;
    if let Some(model) = host::string("npubench") {
        let mode = host::string_or("npumode", "burst");
        let runs = host::int_or("npuruns", 300).max(1) as usize;
        std::thread::spawn(move || match npu_bench(&model, &mode, runs) {
            Ok(line) => bevy::log::info!("NpuBench: RESULT {line}"),
            Err(e) => bevy::log::error!("NpuBench: RESULT FAILED {model}: {e}"),
        });
        return true;
    }
    if host::bool_or("tpuprobe", false) {
        let code = host::string("tpucode");
        std::thread::spawn(move || {
            // As the game's frame thread: the faster cores, nice -8.
            crate::pose::rustpipe::raise_priority_once();
            if let Err(e) = tpu_probe(code.as_deref()) {
                bevy::log::error!("EdgeTpuDirect: probe failed: {e}");
            }
        });
        return true;
    }
    false
}

#[cfg(target_os = "android")]
fn npu_bench(model_path: &str, mode: &str, runs: usize) -> Result<String, String> {
    use std::time::Instant;

    use ort::value::Tensor;

    use crate::pose::rustpipe::engine::{Options, environment, err, npu_session};

    let env = environment()?;
    let bytes = crate::pose::rustpipe::load_model(model_path)?;
    let t0 = Instant::now();
    let session = npu_session(
        &env,
        &bytes,
        &Options {
            perf_mode: mode.into(),
            spin: true,
            offload_io: true,
        },
    )?;
    let init = t0.elapsed().as_millis();
    let input = session.inputs().first().ok_or("no input")?;
    let name = input.name().to_string();
    let shape: Vec<i64> = input
        .dtype()
        .tensor_shape()
        .ok_or("input is not a tensor")?
        .to_vec();
    let size: usize = shape.iter().map(|&d| d.max(1) as usize).product();
    let is_u8 = format!("{:?}", input.dtype()).contains("Uint8");
    let mut session = session;
    let run = |session: &mut ort::session::Session| -> Result<(), String> {
        if is_u8 {
            let data: Vec<u8> = (0..size).map(|i| (i % 255) as u8).collect();
            let t = Tensor::from_array((shape.clone(), data)).map_err(err)?;
            session.run(ort::inputs![name.as_str() => t]).map_err(err)?;
        } else {
            let data: Vec<f32> = (0..size).map(|i| (i % 255) as f32 / 255.0).collect();
            let t = Tensor::from_array((shape.clone(), data)).map_err(err)?;
            session.run(ort::inputs![name.as_str() => t]).map_err(err)?;
        }
        Ok(())
    };
    for _ in 0..20 {
        run(&mut session)?;
    }
    let mut times = Vec::with_capacity(runs);
    for _ in 0..runs {
        let s = Instant::now();
        run(&mut session)?;
        times.push(s.elapsed().as_secs_f64() * 1e3);
    }
    times.sort_by(f64::total_cmp);
    let avg = times.iter().sum::<f64>() / runs as f64;
    Ok(format!(
        "{model_path} mode={mode} init={init} ms avg={avg:.2} ms median={:.2} ms p95={:.2} ms",
        times[runs / 2],
        times[runs * 95 / 100]
    ))
}

#[cfg(target_os = "android")]
fn tpu_probe(precompiled: Option<&str>) -> Result<(), String> {
    use std::time::Instant;

    use crate::pose::rustpipe::edgetpu::{IN_H, IN_W, TpuEngine, TpuOptions};
    use crate::pose::rustpipe::litert::{LiteRtEngine, probe_image};
    use crate::pose::rustpipe::load_model;

    const ASSET: &str = "movenet_heads_512x288.tflite";
    // Code compiled beforehand: a file, else the APK's for this chip, else
    // the .tflite (compiling here, which the vendor service refuses apps).
    let model = match precompiled {
        Some(path) => std::fs::read(path).map_err(|e| format!("{path}: {e}"))?,
        None => match TpuEngine::code_for_this_phone(ASSET) {
            Some((code, name)) => {
                bevy::log::info!("EdgeTpuDirect: TPU code from the APK: {name}");
                code
            }
            None => load_model(ASSET)?,
        },
    };
    let mut cpu = LiteRtEngine::new(load_model(ASSET)?, "cpu")?;
    let (probe, pw, ph) = probe_image();
    cpu.process(&probe, pw, ph, pw * 4, 0, 4)
        .ok_or("the CPU engine failed")?;
    let reference = cpu.heads();
    let d = TpuOptions::default();
    let variants: [(&str, TpuOptions); 11] = [
        ("default", d),
        (
            "no-dmabuf",
            TpuOptions {
                dmabuf_load: false,
                ..d
            },
        ),
        (
            "disable_cmo",
            TpuOptions {
                cache_policy: Some(c"disable_cmo"),
                ..d
            },
        ),
        (
            "coherent",
            TpuOptions {
                cache_policy: Some(c"coherent"),
                ..d
            },
        ),
        ("pinned", TpuOptions { pin: true, ..d }),
        (
            "perf2",
            TpuOptions {
                performance_mode: Some(c"2"),
                ..d
            },
        ),
        (
            "perf3",
            TpuOptions {
                performance_mode: Some(c"3"),
                ..d
            },
        ),
        (
            "perf4",
            TpuOptions {
                performance_mode: Some(c"4"),
                ..d
            },
        ),
        (
            "perf5",
            TpuOptions {
                performance_mode: Some(c"5"),
                ..d
            },
        ),
        (
            "qos",
            TpuOptions {
                qos_boost: true,
                ..d
            },
        ),
        (
            "perf4qos",
            TpuOptions {
                performance_mode: Some(c"4"),
                qos_boost: true,
                ..d
            },
        ),
    ];
    // `--ei tpuruns N`: frames timed per variant (100).
    let n = super::host::int_or("tpuruns", 100).max(1) as usize;
    // `--es tpuvariant default,nnapi`: only those (one process each keeps
    // the CPU clocks and TPU state from one variant out of the next's numbers).
    let only = super::host::string("tpuvariant");
    let wanted = |label: &str| {
        only.as_deref()
            .is_none_or(|o| o.split(',').any(|x| x == label))
    };
    for (label, options) in variants.into_iter().filter(|(l, _)| wanted(l)) {
        let t0 = Instant::now();
        let engine = TpuEngine::new(&model, options);
        let create_ms = t0.elapsed().as_secs_f64() * 1e3;
        let mut engine = match engine {
            Ok(e) => e,
            Err(e) => {
                bevy::log::warn!("EdgeTpuDirect: {label}: create FAILED in {create_ms:.0} ms: {e}");
                continue;
            }
        };
        if engine.process(&probe, pw, ph, pw * 4, 0, 4).is_none() {
            bevy::log::warn!("EdgeTpuDirect: {label}: run FAILED");
            continue;
        }
        let diffs: Vec<String> = engine
            .diffs(reference)
            .iter()
            .map(|(d, r)| format!("{d:.3}/{r:.1}"))
            .collect();
        // The first probe's way, copying everything in and out.
        let mut input = vec![0u8; IN_W * IN_H * 4];
        let mut rows = Vec::new();
        crate::pose::scale::downscale_4_5(&probe, pw, ph, &mut input, false, &mut rows);
        let mut outs = vec![Vec::new(); 4];
        let t0 = Instant::now();
        for _ in 0..n {
            engine.tpu().run_with_copies(&input, &mut outs);
        }
        let copies_ms = t0.elapsed().as_secs_f64() * 1e3 / n as f64;
        // In place, as in game: downscale into the TPU's buffer, decode from its outputs.
        engine.take_stats();
        let t0 = Instant::now();
        for _ in 0..n {
            engine.process(&probe, pw, ph, pw * 4, 0, 4);
        }
        let frame_ms = t0.elapsed().as_secs_f64() * 1e3 / n as f64;
        bevy::log::info!(
            "EdgeTpuDirect: {label}: create {create_ms:.0} ms | outputs max |tpu - cpu|/range {} | with copies {copies_ms:.2} ms/run | in place {frame_ms:.2} ms/frame ({})",
            diffs.join(" "),
            engine.take_stats()
        );
    }
    // NNAPI on the same frames, for comparison.
    if !wanted("nnapi") {
        return Ok(());
    }
    match LiteRtEngine::new(load_model(ASSET)?, "nnapi") {
        Ok(mut nnapi) => {
            for _ in 0..3 {
                nnapi.process(&probe, pw, ph, pw * 4, 0, 4);
            }
            nnapi.take_stats();
            let t0 = Instant::now();
            for _ in 0..n {
                nnapi.process(&probe, pw, ph, pw * 4, 0, 4);
            }
            let frame_ms = t0.elapsed().as_secs_f64() * 1e3 / n as f64;
            bevy::log::info!(
                "EdgeTpuDirect: nnapi: {frame_ms:.2} ms/frame ({})",
                nnapi.take_stats()
            );
        }
        Err(e) => bevy::log::warn!("EdgeTpuDirect: nnapi: unavailable ({e})"),
    }
    Ok(())
}
