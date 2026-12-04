use bevy::prelude::*;
use bevy_embedded_assets::{EmbeddedAssetPlugin, PluginMode};

mod art;
mod avatar;
#[cfg(not(target_arch = "wasm32"))]
mod avatar3d;
// One person at a time works the menus (the host).
mod control;
mod debug_view;
// The core's marks over heads keep off buttons and a game's cards.
mod marks;
// The FULL SCREEN chip when DeX opens the game in a window.
mod fullscreen;
mod gesture;
mod home;
mod intro;
mod launcher;
mod leave;
#[cfg(not(target_arch = "wasm32"))]
mod modules;
mod music;
// The phone's music library, picked in game (Android).
#[cfg_attr(not(target_os = "android"), allow(dead_code))]
mod music_picker;
// The Android host and its services in Rust (no Java: NativeActivity);
// their logic is tested on the desktop too.
#[cfg_attr(not(target_os = "android"), allow(dead_code))]
mod platform;
mod pose;
mod render_exp;
// The family profiles, who is who, and the games' saves (docs/SDK-PROFILES.md).
#[cfg(not(target_arch = "wasm32"))]
mod profiles;
// The 3D tier for game modules (SDK ops 32-60, docs/SDK3D.md).
#[cfg(not(target_arch = "wasm32"))]
mod scene3d;
// Who plays a game: the seated people, out of everyone in view.
mod seats;
mod sfx;
mod single_pass;
// The 3D views' main pass in one render pass (the 3D tier only).
#[cfg(not(target_arch = "wasm32"))]
mod single_pass_3d;
mod theme;
mod thermal;
#[cfg(not(target_arch = "wasm32"))]
mod tts;

/// The music-to-charts engine (crates/dadtainment-chart), for the `francci_chart` tool.
pub use dadtainment_chart as francci_chart;

#[cfg(not(any(target_os = "android", target_arch = "wasm32")))]
mod dev;
#[cfg(not(target_arch = "wasm32"))]
mod gpu_timing;
#[cfg(feature = "profile")]
mod profiler;

/// Android entry point: Android's NativeActivity loads the cdylib and
/// android-activity calls this through the #[bevy_main] generated
/// android_main. The host (camera, options, thermal guard) starts first.
#[bevy_main]
fn main() {
    #[cfg(target_os = "android")]
    {
        // A second activity in this process (Android recreated it, e.g.
        // when it moved between the phone and the DeX display): the game
        // can't attach to it. End the process before the new activity
        // resumes: Android still holds the state the old one saved for the
        // relaunch, so it starts the activity again in a fresh process.
        static STARTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if STARTED.swap(true, std::sync::atomic::Ordering::SeqCst) {
            bevy::log::info!("host: a second activity; restarting the process");
            std::process::exit(0);
        }
        platform::host::start();
    }
    run_game();
    // The game loop ends with the activity: end the process too, so a new
    // activity (e.g. after moving between the phone and the DeX display)
    // gets a fresh one (the native side can't attach to a second activity).
    #[cfg(target_os = "android")]
    std::process::exit(0);
}

pub fn run_game() {
    // Panics to files/crashes.log, before anything can panic.
    #[cfg(target_os = "android")]
    platform::crash_log::install();
    let mut app = App::new();
    app.insert_resource(ClearColor(Color::srgb(0.09, 0.06, 0.14)))
        // No FixedUpdate systems: run the (empty) fixed schedule rarely
        // instead of Bevy's default 64 times a second.
        .insert_resource(Time::<Fixed>::from_hz(2.0))
        // EmbeddedAssetPlugin must be added BEFORE DefaultPlugins so the
        // embedded asset source is registered before the AssetServer starts.
        // ReplaceDefault makes plain load("catch.wav") paths resolve to the
        // embedded copies; the AutoLoad default only serves embedded:// URLs,
        // so on the web assets would be fetched over HTTP and 404.
        .add_plugins(EmbeddedAssetPlugin {
            mode: PluginMode::ReplaceDefault,
        })
        .add_plugins({
            let plugins = DefaultPlugins.set(WindowPlugin {
                primary_window: Some(Window {
                    title: "DadTainment".into(),
                    // Browser build: render into the canvas provided by
                    // web/index.html and track its CSS size. Ignored on native.
                    canvas: Some("#game-canvas".into()),
                    fit_canvas_to_parent: true,
                    ..default()
                }),
                ..default()
            });
            #[cfg(feature = "profile")]
            let plugins = plugins.set(bevy::log::LogPlugin {
                custom_layer: profiler::layer,
                ..default()
            });
            // DAD_PHONE_LIKE (desktop profiling): the phone's code path, so
            // a desktop profile shows the phone's work: meshes' per-frame
            // data built on the CPU (the S21 FE's Adreno 660 has no GPU
            // preprocessing in Bevy 0.15), rendering not pipelined, one
            // worker thread.
            #[cfg(not(any(target_os = "android", target_arch = "wasm32")))]
            let plugins = if std::env::var("DAD_PHONE_LIKE").is_ok() {
                plugins
                    .set(bevy::pbr::PbrPlugin {
                        use_gpu_instance_buffer_builder: false,
                        ..default()
                    })
                    .set(TaskPoolPlugin {
                        task_pool_options: TaskPoolOptions::with_num_threads(1),
                    })
                    .disable::<bevy::render::pipelined_rendering::PipelinedRenderingPlugin>()
            } else {
                plugins
            };
            plugins
        })
        .add_plugins((
            bevy::diagnostic::FrameTimeDiagnosticsPlugin,
            art::ArtPlugin,
            theme::ThemePlugin,
            sfx::SfxPlugin,
            pose::PosePlugin,
            gesture::GesturePlugin,
            seats::SeatsPlugin,
            control::ControlPlugin,
            music::MusicPlugin,
            avatar::AvatarPlugin,
        ))
        .add_plugins((
            // The launcher before the game modules: they run in `Mode::Module`.
            launcher::LauncherPlugin,
            home::HomePlugin,
            // The start-up screen, over the home screen until the camera runs.
            intro::IntroPlugin,
            // The way out of every game: the GAMES chip and its panel.
            leave::LeavePlugin,
            fullscreen::FullScreenPlugin,
        ))
        .add_plugins((
            debug_view::DebugViewPlugin,
            render_exp::RenderExpPlugin,
            thermal::ThermalPlugin,
            single_pass::SinglePassPlugin,
        ));
    // Profile builds (and the desktop with DAD_GPU_PASSES): GPU time per
    // render pass in the log (gpu_timing.rs).
    // What the GPU supports (FP16, Vulkan extensions), logged once.
    #[cfg(not(target_arch = "wasm32"))]
    app.add_plugins(gpu_timing::GpuInfoPlugin);
    #[cfg(not(target_arch = "wasm32"))]
    if gpu_timing::wanted() {
        app.add_plugins(gpu_timing::GpuTimingPlugin);
    }
    // Game packages (WebAssembly modules) and the 3D avatar types (storage
    // buffers, which WebGL2 lacks); not in the browser build.
    #[cfg(not(target_arch = "wasm32"))]
    app.add_plugins((
        modules::ModulesPlugin,
        avatar3d::Avatar3dPlugin,
        scene3d::Scene3dPlugin,
        profiles::ProfilesPlugin,
        single_pass_3d::SinglePass3dPlugin,
    ));
    #[cfg(not(target_arch = "wasm32"))]
    app.add_plugins(tts::TtsPlugin);

    // On the phone, draw a frame when a camera frame's poses arrive (the
    // pose pipeline wakes the loop, see pose::submit_frame): 30 fps, in
    // step with the camera, and without the up-to-a-frame wait of a timer
    // running out of phase with it. The timer is only a fallback for when
    // no poses arrive, and must stay well above a frame: at 50 ms it added
    // ~10 frames/s on top of the camera's 30 (40 fps: more rendering and
    // composition, ~1.7 C warmer in 3 minutes); see also fallback_wait.
    // Mouse/window events don't
    // trigger extra frames: in DeX every mouse move would otherwise render
    // a frame.
    #[cfg(target_os = "android")]
    app.add_plugins((
        platform::render_scale::RenderScalePlugin,
        music_picker::MusicPickerPlugin,
    ));
    #[cfg(target_os = "android")]
    {
        use bevy::winit::{UpdateMode, WinitSettings};
        let mode = UpdateMode::Reactive {
            wait: std::time::Duration::from_millis(250),
            react_to_device_events: false,
            react_to_user_events: true,
            react_to_window_events: false,
        };
        app.insert_resource(WinitSettings {
            focused_mode: mode,
            unfocused_mode: mode,
        })
        .add_systems(Last, fallback_wait);
    }

    #[cfg(not(any(target_os = "android", target_arch = "wasm32")))]
    app.add_plugins(dev::DevPlugin);

    app.run();
}

/// The fallback timer runs on its own schedule (bevy_winit does not restart
/// it when a pose wakes the loop), so at 250 ms it added ~2 frames a second
/// between pose frames: 6% more updates, rendering and composition for
/// nothing. While camera frames arrive they drive every frame and the
/// fallback can wait a second; without them, back to 250 ms.
#[cfg(target_os = "android")]
fn fallback_wait(
    time: Res<Time>,
    stats: Res<pose::PoseStats>,
    mut settings: ResMut<bevy::winit::WinitSettings>,
) {
    use bevy::winit::UpdateMode;
    // The start-up screen sets its own pacing while it animates (intro.rs).
    if intro::running() {
        return;
    }
    // Paused to cool down (thermal.rs): a still card, one frame a second.
    let slow = stats.camera_active(time.elapsed_secs()) || thermal::level() >= 2;
    let wait = std::time::Duration::from_millis(if slow { 1000 } else { 250 });
    if let UpdateMode::Reactive { wait: current, .. } = settings.focused_mode {
        if current != wait {
            let settings = &mut *settings;
            for mode in [&mut settings.focused_mode, &mut settings.unfocused_mode] {
                if let UpdateMode::Reactive { wait: w, .. } = mode {
                    *w = wait;
                }
            }
        }
    }
}
