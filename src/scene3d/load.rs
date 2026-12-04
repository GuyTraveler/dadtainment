//! The frame-cost signal games read as `ctx.frame_load()`: the share of
//! recent frames that missed the core's pacing deadline.
//!
//! Neither fps nor busy time works on the phone. The core paces frames to
//! the camera (~30 fps, lib.rs), so fps sits at ~30 however light the
//! frame; and the time a frame spends in update and render includes waits
//! (the swapchain acquire and present, vsync, the camera pacing), which on
//! a paced device made a measured busy time read ~1.0 of the budget while
//! the phone kept a steady 28-30 fps (Skybound dropped to Low 10 s in).
//!
//! So: a frame *misses* when the time since the previous frame started is
//! over 1.25 x the pacing interval (42 ms on the phone; 1/60 s pacing on a
//! desktop). It was 1.5 x (50 ms) until 2026-11-15, which a GPU-bound game
//! never reached: Splat Squad and Lost Temple ran a steady 22 fps (45 ms
//! frames) on the S10e with a frame load of 0.00, so their governors never
//! stepped down. Camera jitter at a steady 28-30
//! fps stays well under 1.25 x. Waiting for the next camera frame never
//! counts; real overload (CPU or GPU: either delays the next frame) does.
//! The signal is that miss rate, smoothed over ~1 s: 0 when every frame
//! keeps the pace, 0.5 when every other frame is late, 1.0 when none keeps
//! up. Long gaps (a pause, the app in the background: over 0.5 s) aren't
//! frames and don't count.

use std::sync::atomic::{AtomicU32, Ordering};

use bevy::prelude::*;

/// The smoothed miss rate (f32 bits).
static LOAD: AtomicU32 = AtomicU32::new(0);

pub const PACE_S: f32 = if cfg!(target_os = "android") {
    1.0 / 30.0
} else {
    1.0 / 60.0
};
const LATE: f32 = 1.25;
const TAU_S: f32 = 1.0;
const GAP_S: f32 = 0.5;

/// The current smoothed miss rate (0 every frame on time .. 1 none).
pub fn frame_load() -> f32 {
    f32::from_bits(LOAD.load(Ordering::Relaxed))
}

/// One frame: the time since the previous one started; returns the new
/// smoothed rate from the old one.
pub fn step(prev: f32, interval: f32) -> f32 {
    if !(0.0..=GAP_S).contains(&interval) {
        return prev;
    }
    let missed = if interval > PACE_S * LATE { 1.0 } else { 0.0 };
    let a = 1.0 - (-interval / TAU_S).exp();
    prev + (missed - prev) * a
}

pub struct FrameLoadPlugin;

impl Plugin for FrameLoadPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(First, measure);
        timing::add_render_systems(app);
        #[cfg(not(target_os = "android"))]
        counts::add(app);
    }
}

fn measure(time: Res<Time<Real>>) {
    let l = step(frame_load(), time.delta_secs());
    LOAD.store(l.to_bits(), Ordering::Relaxed);
    timing::frame_interval(time.delta_secs());
    // DAD_SLOW_FRAMES=<ms> (desktop): each frame over that long to the log,
    // with the stages last measured (dev.rs).
    #[cfg(not(target_os = "android"))]
    {
        static SLOW: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
        let slow = *SLOW.get_or_init(|| {
            std::env::var("DAD_SLOW_FRAMES")
                .ok()
                .and_then(|s| s.parse::<f32>().ok())
        });
        let ms = time.delta_secs() * 1000.0;
        if slow.is_some_and(|s| ms > s && ms < GAP_S * 1000.0) {
            info!(
                "slow frame {ms:.1} ms at {:.2} s: {}",
                time.elapsed_secs(),
                timing::last_stages()
            );
        }
    }
}

/// Where a frame's time goes, for the 10 s log line (launcher.rs): the
/// longest gap between frames, the render thread's work, and how long it
/// waited for a free swapchain image. A long acquire wait means presented
/// frames are queued up behind the GPU: each queued frame is ~33 ms more
/// between a movement and the TV showing it, even at a steady 30 fps.
pub mod timing {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Instant;

    use bevy::prelude::*;
    use bevy::render::view::window::prepare_windows;
    use bevy::render::{Render, RenderApp, RenderSet};

    // Sums and maxima in microseconds; counts.
    static INTERVAL_MAX: AtomicU64 = AtomicU64::new(0);
    static HITCHES: AtomicU64 = AtomicU64::new(0);
    static RENDER_SUM: AtomicU64 = AtomicU64::new(0);
    static RENDER_MAX: AtomicU64 = AtomicU64::new(0);
    static ACQUIRE_SUM: AtomicU64 = AtomicU64::new(0);
    static ACQUIRE_MAX: AtomicU64 = AtomicU64::new(0);
    static RENDERS: AtomicU64 = AtomicU64::new(0);

    /// One main-world frame's interval (seconds).
    pub fn frame_interval(secs: f32) {
        if secs > super::GAP_S {
            return;
        }
        let us = (secs * 1e6) as u64;
        INTERVAL_MAX.fetch_max(us, Ordering::Relaxed);
        // Two camera frames or more: a visible hitch.
        if secs > super::PACE_S * 2.5 {
            HITCHES.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// The frame's stages, for the breakdown: the main world's update
    /// (First..Last), then extraction (Last to the render schedule's
    /// start), then the render schedule's sets in order. PrepareAssets
    /// isn't in the chain: it lands among ManageViews and Queue.
    /// Within the update: the game module's tick (WASM and its commands)
    /// and the 3D tier's sync after it.
    const STAGES: [&str; 10] = [
        "update", "extract", "cmds", "views", "queue", "sort", "prepare", "graph", "wasm", "s3d",
    ];
    static STAGE_SUM: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
    static STAGE_MAX: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
    static STAGE_LAST: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
    static RENDER_LAST: AtomicU64 = AtomicU64::new(0);
    static ACQUIRE_LAST: AtomicU64 = AtomicU64::new(0);
    static PART_START: AtomicU64 = AtomicU64::new(0);
    /// Main-world marks (microseconds since EPOCH): First's start, Last's.
    static UPDATE_START: AtomicU64 = AtomicU64::new(0);
    static UPDATE_END: AtomicU64 = AtomicU64::new(0);

    fn epoch() -> Instant {
        static E: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
        *E.get_or_init(Instant::now)
    }

    fn now_us() -> u64 {
        epoch().elapsed().as_micros() as u64
    }

    fn stage(i: usize, us: u64) {
        STAGE_SUM[i].fetch_add(us, Ordering::Relaxed);
        STAGE_MAX[i].fetch_max(us, Ordering::Relaxed);
        STAGE_LAST[i].store(us, Ordering::Relaxed);
    }

    /// Each stage's last measured time (ms), for DAD_SLOW_FRAMES.
    pub fn last_stages() -> String {
        let last = |a: &AtomicU64| a.load(Ordering::Relaxed) as f64 / 1e3;
        let mut out = format!(
            "render {:.1} (acquire {:.1}); ",
            last(&RENDER_LAST),
            last(&ACQUIRE_LAST)
        );
        for (i, name) in STAGES.iter().enumerate() {
            let ms = STAGE_LAST[i].load(Ordering::Relaxed) as f64 / 1e3;
            out.push_str(&format!("{}{name} {ms:.1}", if i == 0 { "" } else { ", " }));
        }
        out
    }

    #[derive(Resource, Default)]
    struct Marks {
        start: Option<Instant>,
        acquire: Option<Instant>,
        last: Option<Instant>,
    }

    #[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
    struct MarkSet(u8);

    pub(super) fn add_render_systems(app: &mut App) {
        app.add_systems(First, update_start)
            .add_systems(Last, update_end);
        let (frame, s3d) = (crate::modules::ModuleFrame, super::super::Scene3dSystems);
        app.add_systems(
            Update,
            (
                part_start.before(frame),
                part_end::<8>.after(frame).before(s3d),
                part_end::<9>.after(s3d),
            ),
        );
        let Some(render) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        use RenderSet as S;
        render
            .init_resource::<Marks>()
            .configure_sets(
                Render,
                MarkSet(1).after(S::ExtractCommands).before(S::ManageViews),
            )
            .configure_sets(
                Render,
                MarkSet(2)
                    .after(S::ManageViews)
                    .after(S::PrepareAssets)
                    .before(S::Queue),
            )
            .configure_sets(Render, MarkSet(3).after(S::Queue).before(S::PhaseSort))
            .configure_sets(Render, MarkSet(4).after(S::PhaseSort).before(S::Prepare))
            .configure_sets(Render, MarkSet(5).after(S::Prepare).before(S::Render))
            .configure_sets(Render, MarkSet(6).after(S::Render).before(S::Cleanup))
            .add_systems(Render, begin.in_set(S::ExtractCommands))
            .add_systems(Render, mark::<2>.in_set(MarkSet(1)))
            .add_systems(Render, mark::<3>.in_set(MarkSet(2)))
            .add_systems(Render, mark::<4>.in_set(MarkSet(3)))
            .add_systems(Render, mark::<5>.in_set(MarkSet(4)))
            .add_systems(Render, mark::<6>.in_set(MarkSet(5)))
            .add_systems(Render, mark::<7>.in_set(MarkSet(6)))
            .add_systems(
                Render,
                before_acquire
                    .in_set(S::ManageViews)
                    .before(prepare_windows),
            )
            .add_systems(
                Render,
                after_acquire.in_set(S::ManageViews).after(prepare_windows),
            )
            .add_systems(Render, end.in_set(S::Cleanup));
    }

    fn part_start() {
        PART_START.store(now_us(), Ordering::Relaxed);
    }

    /// Stage I ends now (and the next part starts).
    fn part_end<const I: usize>() {
        let (s, e) = (PART_START.load(Ordering::Relaxed), now_us());
        if s > 0 && e >= s {
            stage(I, e - s);
        }
        PART_START.store(e, Ordering::Relaxed);
    }

    fn update_start() {
        UPDATE_START.store(now_us(), Ordering::Relaxed);
    }

    fn update_end() {
        let (s, e) = (UPDATE_START.load(Ordering::Relaxed), now_us());
        UPDATE_END.store(e, Ordering::Relaxed);
        if s > 0 && e > s {
            stage(0, e - s);
        }
    }

    fn begin(mut m: ResMut<Marks>) {
        let now = Instant::now();
        // Extraction: from the main world's Last to here (single-threaded
        // and unpipelined on the phone; on a desktop it overlaps).
        let (end, t) = (
            UPDATE_END.load(Ordering::Relaxed),
            now.duration_since(epoch()).as_micros() as u64,
        );
        if end > 0 && t > end && t - end < 500_000 {
            stage(1, t - end);
        }
        m.start = Some(now);
        m.last = Some(now);
    }

    /// The end of stage I-1 (set boundary), the start of stage I.
    fn mark<const I: usize>(mut m: ResMut<Marks>) {
        let now = Instant::now();
        if let Some(t) = m.last {
            stage(I, now.duration_since(t).as_micros() as u64);
        }
        m.last = Some(now);
    }

    fn before_acquire(mut m: ResMut<Marks>) {
        m.acquire = Some(Instant::now());
    }

    fn after_acquire(mut m: ResMut<Marks>) {
        if let Some(t) = m.acquire.take() {
            let us = t.elapsed().as_micros() as u64;
            ACQUIRE_LAST.store(us, Ordering::Relaxed);
            ACQUIRE_SUM.fetch_add(us, Ordering::Relaxed);
            ACQUIRE_MAX.fetch_max(us, Ordering::Relaxed);
        }
    }

    fn end(mut m: ResMut<Marks>) {
        if let Some(t) = m.last.take() {
            // Cleanup counts with the graph (both are the frame's tail).
            let us = t.elapsed().as_micros() as u64;
            let graph = STAGE_LAST[7].load(Ordering::Relaxed);
            stage(7, us);
            STAGE_LAST[7].store(graph + us, Ordering::Relaxed);
        }
        if let Some(t) = m.start.take() {
            let us = t.elapsed().as_micros() as u64;
            RENDER_LAST.store(us, Ordering::Relaxed);
            RENDER_SUM.fetch_add(us, Ordering::Relaxed);
            RENDER_MAX.fetch_max(us, Ordering::Relaxed);
            RENDERS.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// The summary since the last call, and resets it.
    pub fn take_summary() -> String {
        let n = RENDERS.swap(0, Ordering::Relaxed).max(1) as f64;
        let ms = |a: &AtomicU64| a.swap(0, Ordering::Relaxed) as f64 / 1e3;
        let render = ms(&RENDER_SUM) / n;
        let render_max = ms(&RENDER_MAX);
        let acquire = ms(&ACQUIRE_SUM) / n;
        let acquire_max = ms(&ACQUIRE_MAX);
        let gap = ms(&INTERVAL_MAX);
        let hitches = HITCHES.swap(0, Ordering::Relaxed);
        let mut stages = String::new();
        for (i, name) in STAGES.iter().enumerate() {
            let (sum, max) = (ms(&STAGE_SUM[i]) / n, ms(&STAGE_MAX[i]));
            stages.push_str(&format!(
                "{}{name} {sum:.1}/{max:.0}",
                if i == 0 { "" } else { ", " }
            ));
        }
        format!(
            "render {render:.1} ms (max {render_max:.0}), acquire wait {acquire:.1} ms (max {acquire_max:.0}), longest gap {gap:.0} ms, hitches {hitches}; stages ms avg/max: {stages}"
        )
    }
}

/// DAD_PERF (desktop): every 10 s, what a frame changes and draws: asset
/// additions and modifications per frame by type (each one re-prepares
/// GPU data), mesh entities (all, visible), cameras and lights.
#[cfg(not(target_os = "android"))]
pub mod counts {
    use bevy::prelude::*;
    use bevy::render::view::VisibleEntities;

    use crate::scene3d::PresentMaterial;
    use crate::scene3d::avatar::{AvatarMat, OutlineMat};
    use crate::scene3d::card::PersonMat;
    use crate::scene3d::material::GameMaterial;

    #[derive(Default)]
    pub struct Tally {
        frames: u32,
        since: f32,
        changes: [u32; 8],
    }

    const NAMES: [&str; 8] = [
        "Mesh",
        "Image",
        "StandardMaterial",
        "GameMaterial",
        "PresentMaterial",
        "AvatarMat",
        "OutlineMat",
        "PersonMat",
    ];

    pub fn add(app: &mut App) {
        if std::env::var("DAD_PERF").is_ok() {
            app.add_systems(Last, log);
        }
    }

    fn n<A: Asset>(e: &mut EventReader<AssetEvent<A>>) -> u32 {
        e.read()
            .filter(|e| matches!(e, AssetEvent::Added { .. } | AssetEvent::Modified { .. }))
            .count() as u32
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn log(
        time: Res<Time<Real>>,
        mut t: Local<Tally>,
        (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h): (
            EventReader<AssetEvent<Mesh>>,
            EventReader<AssetEvent<Image>>,
            EventReader<AssetEvent<StandardMaterial>>,
            EventReader<AssetEvent<GameMaterial>>,
            EventReader<AssetEvent<PresentMaterial>>,
            EventReader<AssetEvent<AvatarMat>>,
            EventReader<AssetEvent<OutlineMat>>,
            EventReader<AssetEvent<PersonMat>>,
        ),
        meshes: Query<&ViewVisibility, With<Mesh3d>>,
        meshes2d: Query<&ViewVisibility, With<Mesh2d>>,
        cams: Query<(&Camera, &VisibleEntities)>,
        lights: Query<(Has<PointLight>, Has<SpotLight>, Has<DirectionalLight>)>,
        entities: Query<Entity>,
    ) {
        let per = [
            n(&mut a),
            n(&mut b),
            n(&mut c),
            n(&mut d),
            n(&mut e),
            n(&mut f),
            n(&mut g),
            n(&mut h),
        ];
        for (s, p) in t.changes.iter_mut().zip(per) {
            *s += p;
        }
        t.frames += 1;
        t.since += time.delta_secs();
        if t.since < 10.0 {
            return;
        }
        let frames = t.frames.max(1) as f32;
        let mut out = String::from("perf counts per frame: changed assets");
        for (name, s) in NAMES.iter().zip(t.changes) {
            if s > 0 {
                out.push_str(&format!(" {name} {:.1}", s as f32 / frames));
            }
        }
        let visible = meshes.iter().filter(|v| v.get()).count();
        out.push_str(&format!(
            "; entities {}, Mesh3d {} ({} visible), Mesh2d {} ({} visible)",
            entities.iter().count(),
            meshes.iter().count(),
            visible,
            meshes2d.iter().count(),
            meshes2d.iter().filter(|v| v.get()).count()
        ));
        let (mut p, mut s, mut dl) = (0, 0, 0);
        for (a, b, c) in &lights {
            p += a as u32;
            s += b as u32;
            dl += c as u32;
        }
        out.push_str(&format!("; lights point {p} spot {s} sun {dl}; cameras:"));
        for (cam, vis) in &cams {
            if cam.is_active {
                let n3: usize = vis.entities.values().map(|v| v.len()).sum();
                out.push_str(&format!(" [order {} visible {n3}]", cam.order));
            }
        }
        info!("{out}");
        *t = Tally::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(mut l: f32, intervals: &[f32], secs: f32) -> f32 {
        let mut t = 0.0;
        while t < secs {
            for &i in intervals {
                l = step(l, i);
                t += i;
            }
        }
        l
    }

    #[test]
    fn keeping_the_camera_pace_is_no_load_however_long_frames_wait() {
        // Steady 28-30 fps paced by the camera (the S21 FE session).
        let l = run(0.0, &[PACE_S, PACE_S * 1.1, PACE_S * 0.95], 10.0);
        assert!(l < 0.05, "{l}");
    }

    #[test]
    fn missing_deadlines_raises_it() {
        // Every other camera frame skipped (15 fps): every frame late.
        let l = run(0.0, &[PACE_S * 2.0], 5.0);
        assert!(l > 0.9, "{l}");
        // One frame late in four.
        let l = run(0.0, &[PACE_S, PACE_S, PACE_S, PACE_S * 2.0], 10.0);
        assert!(l > 0.15 && l < 0.45, "{l}");
        // One hitch barely moves it.
        let l = step(run(0.0, &[PACE_S], 5.0), PACE_S * 3.0);
        assert!(l < 0.15, "{l}");
        // A GPU-bound steady 22 fps (the S10e in Splat Squad): every frame
        // late, though none is two camera frames long.
        let l = run(0.0, &[1.0 / 22.0], 5.0);
        assert!(l > 0.9, "{l}");
    }

    #[test]
    fn pauses_are_not_frames() {
        let l = run(0.3, &[2.0], 10.0);
        assert_eq!(l, 0.3);
    }
}
