//! Desktop-only development helpers, driven by environment variables:
//!
//! - `DAD_AUTOPLAY=<1..4>`: that many players, all bots, and the round starts on its
//!   own (soak testing, tuning, demos).
//! - `DAD_GAME=<id>`: open a game directly instead of the launcher;
//!   `DAD_NEXT_GAME=<id>`: the one after it (when the launcher is reached
//!   again).
//! - `DAD_MUSIC=<file>` (import it as the players' own music, music.rs),
//!   `DAD_SONG=<id|n|user>` (Francci's song) and `DAD_GOAL=<points>`
//!   (Popcorn's tub): shorthands for `DAD_GAME_ARGS` start options.
//! - `DAD_AVATAR=<type>`: draw the players as that avatar type whatever the
//!   game asks (cartoon, dancer, mannequin, neon_suit, comic_ink, chrome,
//!   crystal, particle_swarm, shadow_dancer); `DAD_AVATAR_DETAIL=1..5` a
//!   fixed detail level; `DAD_AVATAR_BACK` the players from behind.
//! - `DAD_PROFILES=<file>`: where the family profiles are kept
//!   (profiles/; default `profiles/profiles.txt`, not in git: personal data).
//! - `DAD_PAUSE_AT=<secs>`: open the leave panel (leave.rs) then.
//! - `DAD_HOME_AT=<secs>`: back to the home screen then (with
//!   `DAD_NEXT_GAME`, the game opens again: a Play Card's second visit).
//! - `DAD_LEAVE=<slot>@<secs>` / `DAD_RETURN=<slot>@<secs>` (comma
//!   separated): in a game, the player in that seat (0 Red, 1 Blue...)
//!   walks out of view, whichever simulated body that is, or comes back;
//!   on the home screen, the body of that number.
//! - `DAD_SEAT=<1..4>`: the first simulated player in view sits straight
//!   down in that seat (seats.rs), e.g. alone on P4 for table tennis.
//! - `DAD_SPECTATORS=<1..3>`: that many simulated people who only watch
//!   (the last bodies, after DAD_AUTOPLAY's): on the sofa, at the side,
//!   now and then raising a hand or walking across in front.
//! - `DAD_SMALL=<slot>[,...]`: those simulated players are small children
//!   (half size).
//! - `DAD_PEOPLE=<1..4>`: that many simulated people standing in view,
//!   without autoplay (they join or take control only when told to).
//! - `DAD_SHOW_TRACKED`: everyone tracked as a thin skeleton (orange:
//!   sitting, blue: legs hidden; faint: spectators) with their active
//!   gauge over the head, to see who the seats leave out and why.
//! - `DAD_RAISE=<slot>@<secs>` / `DAD_ARMS_UP=<slot>@<secs>` (comma
//!   separated): a simulated body holds one hand up (2.5 s: joining,
//!   taking control), or both arms up in a V (3 s: taking control over).
//! - `DAD_INTRO_STILL=<secs>`: hold the start-up screen at that moment
//!   (intro.rs).
//! - `DAD_SCREENSHOT=<path.png>`: save a screenshot after
//!   `DAD_SCREENSHOT_AT` seconds (default 8), then quit; several times
//!   (comma separated) save a frame sequence, `<path>_00.png` on.
//! - `DAD_WINDOW=<w>x<h>`: the window's size in pixels (e.g. 2560x1440
//!   for sharper screenshots); `DAD_NO_TEXT`: no words on screen (HUD
//!   text, pop-ups, the status line), for clean key-art frames;
//!   `DAD_CLEAN`: none of the core's chrome (the GAMES chip, the status
//!   line), the game's own text kept (the render sketch kit's stills).
//! - `DAD_FULLSCREEN`: borderless full screen (playing on a laptop or PC
//!   connected to a TV), on the TV: the screen on HDMI, else another
//!   outside screen, else the most pixels (`DAD_MONITOR=<n|name>`: that
//!   screen; platform/displays.rs). `DAD_POSE_PORT=<port>`: the webcam pose port
//!   (pose/udp.rs). `DAD_FPS=<n>`: cap the
//!   frame rate (60 by default with `DAD_FULLSCREEN`; 0: no cap), presented
//!   in mailbox mode for even frame times (`DAD_PRESENT=fifo`: vsync queue).
//! - `DAD_CAMERA=<index|name>` (Windows): the engine reads that webcam
//!   itself and tracks the players on the GPU, no other program needed
//!   (pose/desktop; tools/play_laptop.cmd). `DAD_POSE_DEVICE=gpu|cpu`,
//!   `DAD_POSE_ENGINE=auto|blazepose|movenet`, `DAD_POSES=<1..4>` (a
//!   fixed pose count), `DAD_CAMERA_KEEP_FPS=1` (30 fps in dim light, a
//!   darker picture), `DAD_POSE_MODELS=<dir>`, `DAD_ORT_DIR=<dir>`.
//! - `DAD_STATS=<file>`: frame and pose timing every 2 s (laptop play;
//!   `1`: to the console), with the desktop camera's rate, inference time
//!   and delay when `DAD_CAMERA` runs.
//! - `DAD_AB_SHOTS=<prefix>` (with `DAD_STILL`): three screenshots of one
//!   frozen moment from `DAD_SCREENSHOT_AT`: `<prefix>_new1.png`, then
//!   with Bevy's own 3D passes and bloom (render_exp.rs TWO_PASSES |
//!   BEVY_BLOOM) `<prefix>_bevy.png`, then `<prefix>_new2.png`; then quit.
//!   The engine's render-cost changes must leave all three identical.
//!   `DAD_AB_BITS=<bits>`: other bits for the middle shot.
//!   `DAD_AB_SEQ=<bits>,<bits>,...`: instead, one shot per entry
//!   (`<prefix>_<i>_<bits>.png`), e.g. a reference and its variants.
//! - `DAD_SLOW_FRAMES=<ms>`: every frame longer than that to the log, with
//!   the frame stages last measured (scene3d/load.rs timing), to find what
//!   a hitch was.
//! - `DAD_GPU_PASSES`: GPU time per render pass in the log every 10 s
//!   (gpu_timing.rs; profile builds always).
//! - `DAD_BLOOM_LEAN_FORM=0|1`: the lean bloom's last composite
//!   (scene3d/bloom.rs; comparison shots).
//! - `DAD_PERF`: every 10 s, asset changes per frame by type, mesh entities
//!   (all, visible), lights and cameras (scene3d/load.rs `counts`).
//! - `DAD_AS_PHONE`: games are told they run on a phone (FLAG_PHONE:
//!   their phone quality tiers and phone-only paths; modules/mod.rs).
//! - `DAD_PHONE_LIKE`: the phone's render path (meshes' per-frame data
//!   built on the CPU, no pipelined rendering, one worker thread; lib.rs),
//!   for profiles (`--features profile`) that rank costs as the phone does.

use bevy::prelude::*;
use bevy::render::view::screenshot::{Screenshot, save_to_disk};

use crate::pose::sim::SimState;

pub struct DevPlugin;

impl Plugin for DevPlugin {
    fn build(&self, app: &mut App) {
        // DAD_MSAA=1|2|4: anti-aliasing samples (comparison screenshots).
        if let Some(samples) = std::env::var("DAD_MSAA")
            .ok()
            .and_then(|s| s.parse::<u32>().ok())
        {
            let msaa = match samples {
                1 => Msaa::Off,
                2 => Msaa::Sample2,
                _ => Msaa::Sample4,
            };
            app.add_systems(
                PostStartup,
                move |mut cameras: Query<&mut Msaa, With<Camera2d>>| {
                    for mut m in &mut cameras {
                        *m = msaa;
                    }
                },
            );
        }
        // DAD_RENDEREXP=<bits>: render experiments (src/render_exp.rs).
        if let Some(bits) = std::env::var("DAD_RENDEREXP")
            .ok()
            .and_then(|s| s.parse::<u32>().ok())
        {
            crate::render_exp::RENDER_EXP.store(bits, std::sync::atomic::Ordering::Relaxed);
        }
        // DAD_STILL=<secs>: player 1 ignores the mouse and the game freezes
        // at that time, so screenshots of different settings match.
        if let Some(at) = std::env::var("DAD_STILL")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
        {
            app.add_systems(Startup, |mut sim: ResMut<SimState>| {
                sim.ignore_cursor = true
            })
            .add_systems(
                Update,
                move |real: Res<Time<Real>>, mut virt: ResMut<Time<Virtual>>| {
                    if real.elapsed_secs() >= at && !virt.is_paused() {
                        virt.pause();
                    }
                },
            );
        }
        // DAD_HOME_AT=<secs>: back to the home screen then (as GO BACK);
        // with DAD_NEXT_GAME the game opens again (the Play Card's second
        // visit this session: its express summary).
        if let Some(at) = std::env::var("DAD_HOME_AT")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
        {
            app.add_systems(
                Update,
                move |real: Res<Time<Real>>,
                      mut done: Local<bool>,
                      mut next: ResMut<NextState<crate::launcher::Mode>>| {
                    if !*done && real.elapsed_secs() >= at {
                        *done = true;
                        crate::leave::set_end_choice(false);
                        next.set(crate::launcher::Mode::Launcher);
                    }
                },
            );
        }
        // DAD_PAUSE_AT=<secs>: open the leave panel then (leave.rs).
        if let Some(at) = std::env::var("DAD_PAUSE_AT")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
        {
            app.add_systems(
                Update,
                move |real: Res<Time<Real>>, mut done: Local<bool>| {
                    if !*done && real.elapsed_secs() >= at {
                        *done = true;
                        crate::leave::REQUEST.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                },
            );
        }
        // DAD_WINDOW=<w>x<h>: the window's size in pixels (larger, sharper
        // screenshots: launcher card art is made from 2560x1440 ones).
        if let Some((w, h)) = std::env::var("DAD_WINDOW").ok().and_then(|s| {
            let (w, h) = s.split_once('x')?;
            Some((w.trim().parse::<f32>().ok()?, h.trim().parse::<f32>().ok()?))
        }) {
            app.add_systems(Startup, move |mut windows: Query<&mut Window>| {
                for mut window in &mut windows {
                    window.resolution.set_scale_factor_override(Some(1.0));
                    window.resolution.set(w, h);
                }
            });
        }
        // DAD_FULLSCREEN: borderless full screen on the TV (playing on a
        // laptop or PC connected to it): the screen on HDMI, else any other
        // outside screen, else the most pixels (platform/displays.rs;
        // DAD_MONITOR=<n|name> picks one).
        if std::env::var("DAD_FULLSCREEN").is_ok() {
            app.add_systems(Update, crate::platform::displays::fullscreen_on_best);
        }
        // DAD_FPS=<n>: cap the frame rate (playing on a laptop: the poses
        // arrive at ~30 Hz and a TV shows 60, so frames beyond that are
        // only heat and fan noise). On by default at 60 with
        // DAD_FULLSCREEN; DAD_FPS=0 lifts the cap.
        let cap = std::env::var("DAD_FPS")
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .or(std::env::var("DAD_FULLSCREEN").is_ok().then_some(60.0));
        // With the cap, present in mailbox mode (no tearing, no waiting for
        // the display's refresh): with the default vsync queue, the cap's
        // timer and the display's refresh drift against each other and
        // frames alternate ~5 and ~50 ms (laptop sweep 2026-11-21: p95
        // 31-47 ms in 4 of 6 games; mailbox: 17.2-17.5 ms in all six).
        // DAD_PRESENT=fifo keeps the vsync queue.
        if cap.is_some_and(|f| f > 0.0)
            && std::env::var("DAD_PRESENT").map_or(true, |p| p != "fifo")
        {
            app.add_systems(Startup, |mut windows: Query<&mut Window>| {
                for mut window in &mut windows {
                    window.present_mode = bevy::window::PresentMode::Mailbox;
                }
            });
        }
        if let Some(fps) = cap.filter(|f| *f > 0.0) {
            let frame = std::time::Duration::from_secs_f64(1.0 / fps);
            let pace = move |mut next: Local<Option<std::time::Instant>>| {
                let now = std::time::Instant::now();
                let due = next.map_or(now, |t| t.max(now - frame));
                if due > now {
                    std::thread::sleep(due - now);
                }
                *next = Some(due + frame);
            };
            // The wait is on the render thread, after the frame is
            // presented (the main thread then waits for it to extract the
            // next): waiting on the main thread, at the end of its update,
            // the render thread's present stalled ~16 ms several times a
            // second in the games with sun shadows (Climb, Splat Squad:
            // ~31 ms frames; DAD_SLOW_FRAMES, 2026-11-23). DAD_CAP_MAIN:
            // the wait on the main thread as before (comparisons).
            let render = std::env::var("DAD_CAP_MAIN")
                .is_err()
                .then(|| app.get_sub_app_mut(bevy::render::RenderApp))
                .flatten();
            match render {
                Some(render) => {
                    render.add_systems(
                        bevy::render::Render,
                        pace.in_set(bevy::render::RenderSet::Cleanup),
                    );
                }
                None => {
                    app.add_systems(Last, pace);
                }
            }
        }
        // DAD_STATS=<file>: frame and pose timing every 2 s (laptop play
        // diagnostics).
        if let Ok(path) = std::env::var("DAD_STATS") {
            app.insert_resource(StatsLog::new(&path))
                .add_systems(Last, stats_log);
        }
        // DAD_NO_TEXT: no words on screen (game HUD text, pop-ups, the
        // status line): clean frames for key art.
        if std::env::var("DAD_NO_TEXT").is_ok() {
            app.add_systems(
                PostUpdate,
                |mut texts: Query<&mut Visibility, With<Text2d>>| {
                    for mut v in &mut texts {
                        if *v != Visibility::Hidden {
                            *v = Visibility::Hidden;
                        }
                    }
                },
            );
        }
        // DAD_CLEAN: none of the core's own chrome over a game (the GAMES
        // chip, the status line), the game's own text kept: stills from
        // a render sketch kit.
        if std::env::var("DAD_CLEAN").is_ok() {
            type Chrome = Or<(
                With<crate::leave::LeaveChip>,
                With<crate::launcher::StatusText>,
            )>;
            app.add_systems(PostUpdate, |mut chrome: Query<&mut Visibility, Chrome>| {
                for mut v in &mut chrome {
                    v.set_if_neq(Visibility::Hidden);
                }
            });
        }
        // DAD_AUTOPLAY=1..4: that many players, all bots (default 4).
        // DAD_GAME=<id>: open that game instead of the launcher (popcorn, ...).
        // DAD_GAME_ARGS="key=value ...": start options for a game module.
        if let Ok(args) = std::env::var("DAD_GAME_ARGS") {
            if let Ok(mut a) = crate::modules::GAME_ARGS.lock() {
                *a = args;
            }
        }
        if let Ok(id) = std::env::var("DAD_GAME") {
            crate::launcher::request_game(&id);
        }
        // DAD_NEXT_GAME=<id>: the game the launcher opens when it's reached
        // again (after DAD_GAME's).
        if let Ok(next) = std::env::var("DAD_NEXT_GAME") {
            app.add_systems(
                OnEnter(crate::launcher::Mode::Launcher),
                move |mut entered: Local<u32>| {
                    *entered += 1;
                    if *entered == 2 {
                        crate::launcher::request_game(&next);
                    }
                },
            );
        }
        if let Ok(n) = std::env::var("DAD_AUTOPLAY") {
            // Autoplay plays Popcorn Party unless DAD_GAME names another;
            // menus advance on their own, as with --ez autoplay on the phone.
            if std::env::var("DAD_GAME").is_err() {
                crate::launcher::request_game("popcorn");
            }
            crate::launcher::AUTOPLAY.store(true, std::sync::atomic::Ordering::Relaxed);
            let n = n
                .parse::<usize>()
                .ok()
                .filter(|n| (1..=4).contains(n))
                .unwrap_or(4);
            app.add_systems(Startup, move |mut sim: ResMut<SimState>| {
                for i in 0..4 {
                    sim.present[i] = i < n;
                    sim.bot[i] = i < n;
                }
            });
        }
        // DAD_SEAT=<1..4>: the first person in view takes that seat at once.
        if let Some(seat) = std::env::var("DAD_SEAT")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|n| (1..=4).contains(n))
        {
            crate::seats::DEV_SEAT.store(seat, std::sync::atomic::Ordering::Relaxed);
        }
        // DAD_LEAVE=<slot>@<secs>[,...]: that simulated player walks out of
        // view at that time (a player leaving mid-round, e.g. a parent who
        // set the game up for the children).
        // DAD_RETURN=<slot>@<secs>[,...]: that simulated player comes back
        // into view then (a bowler back from a break).
        let plan = |var: &str| -> Vec<(usize, f32)> {
            std::env::var(var)
                .unwrap_or_default()
                .split(',')
                .filter_map(|l| {
                    let (slot, at) = l.split_once('@')?;
                    Some((slot.trim().parse().ok()?, at.trim().parse().ok()?))
                })
                .filter(|&(slot, _)| slot < 4)
                .collect()
        };
        // DAD_RAISE=<slot>@<secs>[,...]: that simulated body holds one hand
        // up, still, for 2.5 s then (joining a seat, taking control).
        // DAD_ARMS_UP=<slot>@<secs>[,...]: both arms up in a V for 3 s
        // then (taking control over from whoever has it, control.rs).
        let poses: Vec<(usize, f32, f32, crate::pose::sim::SimPose)> = plan("DAD_RAISE")
            .into_iter()
            .map(|(s, at)| (s, at, 2.5, crate::pose::sim::SimPose::HandUp))
            .chain(
                plan("DAD_ARMS_UP")
                    .into_iter()
                    .map(|(s, at)| (s, at, 3.0, crate::pose::sim::SimPose::ArmsUp)),
            )
            .collect();
        if !poses.is_empty() {
            app.add_systems(
                Update,
                move |time: Res<Time<Real>>, mut sim: ResMut<SimState>| {
                    let now = time.elapsed_secs();
                    for slot in 0..4 {
                        let pose = poses
                            .iter()
                            .find(|p| p.0 == slot && now >= p.1 && now < p.1 + p.2)
                            .map_or(Default::default(), |p| p.3);
                        if sim.pose[slot] != pose {
                            sim.pose[slot] = pose;
                            info!("dev: player {} pose {pose:?}", slot + 1);
                        }
                    }
                },
            );
        }
        // DAD_PEOPLE=<1..4>: that many simulated people in view (bots
        // standing at their places), without autoplay: nobody joins or
        // takes control unless DAD_RAISE / DAD_ARMS_UP says so.
        if let Some(n) = std::env::var("DAD_PEOPLE")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|n| (1..=4).contains(n))
        {
            app.add_systems(Startup, move |mut sim: ResMut<SimState>| {
                for i in 0..4 {
                    sim.present[i] = i < n;
                }
                sim.ignore_cursor = true;
            });
        }
        // DAD_SMALL=<slot>[,...]: those simulated players are small
        // children (half a grown-up's size).
        let small: Vec<usize> = std::env::var("DAD_SMALL")
            .unwrap_or_default()
            .split(',')
            .filter_map(|s| s.trim().parse().ok())
            .filter(|&s| s < 4)
            .collect();
        if !small.is_empty() {
            app.add_systems(Startup, move |mut sim: ResMut<SimState>| {
                for &s in &small {
                    sim.size[s] = 0.5;
                }
            });
        }
        // DAD_SHOW_TRACKED: everyone the tracker follows drawn as a thin
        // skeleton over the game (white standing, orange sitting, blue legs
        // hidden; faint: a spectator), with their active gauge as a bar
        // over the head (the line: clearly playing) and in words, to see
        // who the seats leave out and why.
        if std::env::var("DAD_SHOW_TRACKED").is_ok() {
            app.add_systems(Update, show_tracked.after(crate::pose::PoseSystems));
        }
        // DAD_SPECTATORS=<1..3>: that many more simulated people, the last
        // bodies (after DAD_AUTOPLAY's bots), who only watch: sitting back
        // on the sofa or standing at the side, raising a hand now and then,
        // walking across in front of everyone (sim.rs). They must never
        // take a seat or a player's place.
        if let Some(n) = std::env::var("DAD_SPECTATORS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|n| (1..=3).contains(n))
        {
            app.add_systems(PostStartup, move |mut sim: ResMut<SimState>| {
                for i in 4 - n..4 {
                    sim.present[i] = true;
                    sim.bot[i] = true;
                    sim.spectator[i] = true;
                }
                info!("dev: {n} spectators (simulated bodies {}..4)", 5 - n);
            });
        }
        // (The slot is the seat, by colour: 0 Red, 1 Blue. In a game the
        // simulated body in that seat walks off, whichever body that is:
        // bodies sit in the order the tracker meets them, not by number,
        // so "body 1" could be Red's player. The one who left for a seat
        // comes back for it. On the home screen, the body of that number.)
        let (leaves, returns) = (plan("DAD_LEAVE"), plan("DAD_RETURN"));
        if !leaves.is_empty() || !returns.is_empty() {
            app.add_systems(
                Update,
                move |time: Res<Time<Real>>,
                      mut sim: ResMut<SimState>,
                      seats: Res<crate::seats::Seats>,
                      tracked: Res<crate::pose::Tracked>,
                      mut gone: Local<[Option<usize>; 4]>,
                      mut done: Local<Vec<bool>>| {
                    let now = time.elapsed_secs();
                    done.resize(leaves.len() + returns.len(), false);
                    for (k, (&(slot, at), present)) in leaves
                        .iter()
                        .map(|l| (l, false))
                        .chain(returns.iter().map(|r| (r, true)))
                        .enumerate()
                    {
                        // (Once each: the seat keeps its player's tracked
                        // slot a moment after they go, so a second look
                        // would find the other body.)
                        if done[k] || now < at {
                            continue;
                        }
                        done[k] = true;
                        let body = if present {
                            gone[slot].take().unwrap_or(slot)
                        } else {
                            // The body nearest the seat's player, as tracked.
                            let x = seats
                                .tracked_of(slot)
                                .and_then(|t| tracked.slots[t].as_ref())
                                .and_then(|p| {
                                    let hips: Vec<f32> = [
                                        crate::pose::landmark::LEFT_HIP,
                                        crate::pose::landmark::RIGHT_HIP,
                                    ]
                                    .iter()
                                    .filter_map(|&j| p.joint(j))
                                    .map(|v| v.x)
                                    .collect();
                                    (!hips.is_empty())
                                        .then(|| hips.iter().sum::<f32>() / hips.len() as f32)
                                });
                            let nearest = x.and_then(|x| {
                                (0..4)
                                    .filter(|&i| sim.present[i] && !sim.spectator[i])
                                    .min_by(|&a, &b| {
                                        (sim.body_x[a] - x)
                                            .abs()
                                            .total_cmp(&(sim.body_x[b] - x).abs())
                                    })
                            });
                            let b = nearest.unwrap_or(slot);
                            if sim.present[b] {
                                gone[slot] = Some(b);
                            }
                            b
                        };
                        if sim.present[body] != present {
                            sim.present[body] = present;
                            info!(
                                "dev: seat {}'s player (simulated body {}) {}",
                                slot + 1,
                                body + 1,
                                if present { "came back" } else { "left" }
                            );
                        }
                    }
                },
            );
        }
        // DAD_AVATAR=<type>: draw players as that avatar type whatever the
        // game asks (avatar3d/).
        if let Ok(style) = std::env::var("DAD_AVATAR") {
            crate::avatar::set_style_override(&style);
        }
        // DAD_AVATAR_DETAIL=1..5: a fixed avatar detail level; DAD_AVATAR_BACK:
        // the players from behind.
        if let Some(level) = std::env::var("DAD_AVATAR_DETAIL")
            .ok()
            .and_then(|s| s.parse().ok())
        {
            crate::avatar3d::set_fixed_detail(level);
        }
        if std::env::var("DAD_AVATAR_BACK").is_ok() {
            crate::avatar3d::set_back_override(true);
        }
        // DAD_SONG=<id|n|user> (Francci's song) and DAD_GOAL=<points>
        // (Popcorn's tub size): shorthands for the games' start options.
        let mut extra = Vec::new();
        if let Ok(song) = std::env::var("DAD_SONG") {
            extra.push(format!("song={song}"));
        }
        if let Ok(goal) = std::env::var("DAD_GOAL") {
            extra.push(format!("goal={goal}"));
        }
        if !extra.is_empty() {
            if let Ok(mut a) = crate::modules::GAME_ARGS.lock() {
                extra.insert(0, std::mem::take(&mut *a));
                *a = extra.join(" ").trim().to_string();
            }
        }
        // DAD_AB_SEQ=<bits>,<bits>,... (with DAD_AB_SHOTS and DAD_STILL):
        // one shot per entry of the frozen moment, `<prefix>_<i>_<bits>.png`,
        // each with those render_exp bits added to DAD_RENDEREXP's (one
        // reference and several variants of the same frame); then quit.
        let seq: Option<Vec<u32>> = std::env::var("DAD_AB_SEQ")
            .ok()
            .map(|s| s.split(',').filter_map(|b| b.trim().parse().ok()).collect());
        if let (Ok(prefix), Some(seq)) = (std::env::var("DAD_AB_SHOTS"), seq) {
            let at = std::env::var("DAD_SCREENSHOT_AT")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(8.0);
            let base = crate::render_exp::RENDER_EXP.load(std::sync::atomic::Ordering::Relaxed);
            app.add_systems(
                Update,
                move |mut commands: Commands,
                      time: Res<Time<Real>>,
                      mut step: Local<usize>,
                      mut exit: EventWriter<AppExit>| {
                    use std::sync::atomic::Ordering;
                    // Even steps set the bits, odd ones shoot 2 s later (a
                    // resize or a new bloom chain settles in a few frames).
                    let now = time.elapsed_secs();
                    let i = *step / 2;
                    if now < at + *step as f32 * 2.0 {
                        return;
                    }
                    match seq.get(i) {
                        Some(&bits) if *step % 2 == 0 => {
                            crate::render_exp::RENDER_EXP.store(base | bits, Ordering::Relaxed)
                        }
                        Some(&bits) => {
                            commands
                                .spawn(Screenshot::primary_window())
                                .observe(save_to_disk(format!("{prefix}_{i}_{bits}.png")));
                        }
                        None => {
                            exit.send(AppExit::Success);
                        }
                    }
                    *step += 1;
                },
            );
        } else if let Ok(prefix) = std::env::var("DAD_AB_SHOTS") {
            let at = std::env::var("DAD_SCREENSHOT_AT")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(8.0);
            // DAD_AB_BITS: other render_exp bits for the middle shot.
            let bits = std::env::var("DAD_AB_BITS")
                .ok()
                .and_then(|s| s.parse::<u32>().ok());
            app.add_systems(
                Update,
                move |mut commands: Commands,
                      time: Res<Time<Real>>,
                      mut step: Local<u8>,
                      mut exit: EventWriter<AppExit>| {
                    use crate::render_exp::{BEVY_BLOOM, RENDER_EXP, TWO_PASSES};
                    use std::sync::atomic::Ordering;
                    let now = time.elapsed_secs();
                    // A shot, then 1.5 s for it to save and the next setting to settle.
                    let shot = |commands: &mut Commands, name: &str| {
                        commands
                            .spawn(Screenshot::primary_window())
                            .observe(save_to_disk(format!("{prefix}_{name}.png")));
                    };
                    match *step {
                        0 if now >= at => shot(&mut commands, "new1"),
                        1 if now >= at + 1.5 => {
                            RENDER_EXP.fetch_or(
                                bits.unwrap_or(TWO_PASSES | BEVY_BLOOM),
                                Ordering::Relaxed,
                            );
                        }
                        2 if now >= at + 3.0 => shot(&mut commands, "bevy"),
                        3 if now >= at + 4.5 => {
                            RENDER_EXP.fetch_and(
                                !bits.unwrap_or(TWO_PASSES | BEVY_BLOOM),
                                Ordering::Relaxed,
                            );
                        }
                        4 if now >= at + 6.0 => shot(&mut commands, "new2"),
                        5 if now >= at + 7.5 => {
                            exit.send(AppExit::Success);
                        }
                        _ => return,
                    }
                    *step += 1;
                },
            );
        }
        if let Some(path) = std::env::var_os("DAD_SCREENSHOT") {
            // One time, or several (comma separated: a frame sequence,
            // `<path>_<i>.png`).
            let mut at: Vec<f32> = std::env::var("DAD_SCREENSHOT_AT")
                .unwrap_or_default()
                .split(',')
                .filter_map(|s| s.trim().parse().ok())
                .collect();
            if at.is_empty() {
                at.push(8.0);
            }
            app.insert_resource(ScreenshotPlan {
                path: path.to_string_lossy().into_owned(),
                at,
                taken: 0,
            })
            .add_systems(Update, take_screenshot);
        }
    }
}

/// DAD_SHOW_TRACKED: a thin skeleton for everyone tracked (one mesh,
/// rebuilt each frame: a development aid only).
fn show_tracked(
    mut commands: Commands,
    time: Res<Time>,
    tracked: Res<crate::pose::Tracked>,
    seats: Res<crate::seats::Seats>,
    postures: Res<crate::pose::posture::Postures>,
    material: Res<crate::art::ArtMaterial>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut mesh: Local<Option<Handle<Mesh>>>,
    mut labels: Local<Vec<Entity>>,
    mut texts: Query<(&mut Text2d, &mut Transform, &mut Visibility)>,
) {
    use crate::pose::landmark as lm;
    const BONES: [(usize, usize); 12] = [
        (lm::LEFT_SHOULDER, lm::RIGHT_SHOULDER),
        (lm::LEFT_HIP, lm::RIGHT_HIP),
        (lm::LEFT_SHOULDER, lm::LEFT_HIP),
        (lm::RIGHT_SHOULDER, lm::RIGHT_HIP),
        (lm::LEFT_SHOULDER, lm::LEFT_ELBOW),
        (lm::LEFT_ELBOW, lm::LEFT_WRIST),
        (lm::RIGHT_SHOULDER, lm::RIGHT_ELBOW),
        (lm::RIGHT_ELBOW, lm::RIGHT_WRIST),
        (lm::LEFT_HIP, lm::LEFT_KNEE),
        (lm::LEFT_KNEE, lm::LEFT_ANKLE),
        (lm::RIGHT_HIP, lm::RIGHT_KNEE),
        (lm::RIGHT_KNEE, lm::RIGHT_ANKLE),
    ];
    let now = time.elapsed_secs();
    let mut shape = crate::art::Shape::new();
    if labels.is_empty() {
        for _ in 0..crate::pose::MAX_PLAYERS {
            let e = commands
                .spawn((
                    Text2d::new(""),
                    TextFont {
                        font_size: 22.0,
                        ..default()
                    },
                    Transform::from_xyz(0.0, 0.0, crate::theme::z::HUD + 0.6),
                    Visibility::Hidden,
                ))
                .id();
            labels.push(e);
        }
    }
    let mut shown = [false; crate::pose::MAX_PLAYERS];
    for (s, p) in tracked.iter() {
        // Orange: sitting; blue: legs hidden (neither); white: standing.
        // Faint: a spectator.
        let pose = postures.0[s];
        let base = if pose.sitting {
            Color::srgb(1.0, 0.6, 0.2)
        } else if pose.standing {
            Color::WHITE
        } else {
            Color::srgb(0.5, 0.75, 1.0)
        };
        let spectator = seats.capacity() > 0 && seats.spectator(s, now);
        let colour = base.with_alpha(if spectator { 0.5 } else { 0.95 });
        for (a, b) in BONES {
            if let (Some(a), Some(b)) = (p.joint(a), p.joint(b)) {
                shape.line(a, b, 4.0, colour);
            }
        }
        let Some(nose) = p.joint(lm::NOSE) else {
            continue;
        };
        shape.circle(nose, p.torso_length() * 0.12, colour);
        // The active gauge over the head: a bar (the mark: clearly playing).
        let gauge = if seats.capacity() > 0 {
            seats.gauge(s)
        } else {
            pose.gauge(0.0)
        };
        let at = nose + Vec2::new(0.0, p.torso_length() * 0.5 + 24.0);
        let (w, h) = (120.0, 12.0);
        shape.rounded_rect(
            at,
            Vec2::new(w + 4.0, h + 4.0),
            3.0,
            Color::srgba(0.0, 0.0, 0.0, 0.7),
            Color::srgba(0.0, 0.0, 0.0, 0.7),
        );
        let fill = if gauge >= 0.5 {
            Color::srgb(0.3, 0.9, 0.4)
        } else if gauge >= 0.3 {
            Color::srgb(0.95, 0.8, 0.3)
        } else {
            Color::srgb(0.9, 0.35, 0.3)
        };
        let len = (w * gauge).max(1.0);
        shape.rounded_rect(
            at + Vec2::new((len - w) * 0.5, 0.0),
            Vec2::new(len, h),
            2.0,
            fill,
            fill,
        );
        shape.line(
            at + Vec2::new(0.0, -h),
            at + Vec2::new(0.0, h),
            2.0,
            Color::WHITE,
        );
        if let Ok((mut t, mut tf, mut v)) = texts.get_mut(labels[s]) {
            let word = if pose.sitting {
                "SITTING"
            } else if pose.standing {
                "STANDING"
            } else {
                "LEGS HIDDEN"
            };
            let line = format!(
                "{s}: {word} {gauge:.2}{}",
                if spectator { " watching" } else { "" }
            );
            if t.0 != line {
                t.0 = line;
            }
            tf.translation = (at + Vec2::new(0.0, 24.0)).extend(crate::theme::z::HUD + 0.6);
            v.set_if_neq(Visibility::Inherited);
            shown[s] = true;
        }
    }
    for (s, &e) in labels.iter().enumerate() {
        if !shown[s] {
            if let Ok((_, _, mut v)) = texts.get_mut(e) {
                v.set_if_neq(Visibility::Hidden);
            }
        }
    }
    match mesh.as_ref() {
        Some(h) => {
            meshes.insert(h, shape.mesh());
        }
        None => {
            let h = meshes.add(shape.mesh());
            commands.spawn((
                Mesh2d(h.clone()),
                MeshMaterial2d(material.0.clone()),
                Transform::from_xyz(0.0, 0.0, crate::theme::z::HUD + 0.5),
            ));
            *mesh = Some(h);
        }
    }
}

#[derive(Resource)]
struct ScreenshotPlan {
    path: String,
    at: Vec<f32>,
    taken: usize,
}

fn take_screenshot(
    mut commands: Commands,
    time: Res<Time<Real>>,
    mut plan: ResMut<ScreenshotPlan>,
    mut exit: EventWriter<AppExit>,
) {
    let now = time.elapsed_secs();
    if let Some(&at) = plan.at.get(plan.taken) {
        if now >= at {
            let path = if plan.at.len() > 1 {
                plan.path
                    .replace(".png", &format!("_{:02}.png", plan.taken))
            } else {
                plan.path.clone()
            };
            plan.taken += 1;
            commands
                .spawn(Screenshot::primary_window())
                .observe(save_to_disk(path));
        }
    } else if now >= plan.at.last().copied().unwrap_or(0.0) + 1.5 {
        exit.send(AppExit::Success);
    }
}

/// DAD_STATS: what limits fluid movement when playing on a PC. Every 2 s,
/// one line: render rate, frame times (median, 95th percentile, worst),
/// hitches over 50 ms, and how evenly camera poses arrive.
#[derive(Resource)]
struct StatsLog {
    out: Option<std::fs::File>,
    frames: Vec<f32>,
    pose_gaps: Vec<f32>,
    last_pose: f32,
    since: f32,
    /// Most people the tracker followed / players seated in this window:
    /// raw detections that never reach these were phantoms it held back.
    max_tracked: usize,
    max_players: usize,
}

impl StatsLog {
    fn new(path: &str) -> Self {
        let out = (!path.is_empty() && path != "1")
            .then(|| std::fs::File::create(path).ok())
            .flatten();
        Self {
            out,
            frames: Vec::new(),
            pose_gaps: Vec::new(),
            last_pose: f32::NEG_INFINITY,
            since: 0.0,
            max_tracked: 0,
            max_players: 0,
        }
    }
}

fn percentile(sorted: &[f32], p: f32) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    sorted[((sorted.len() - 1) as f32 * p).round() as usize]
}

fn stats_log(
    real: Res<Time<Real>>,
    stats: Res<crate::pose::PoseStats>,
    tracked: Res<crate::pose::Tracked>,
    players: Res<crate::pose::Players>,
    mut log: ResMut<StatsLog>,
) {
    use std::io::Write;
    let now = real.elapsed_secs();
    log.frames.push(real.delta_secs() * 1000.0);
    log.max_tracked = log.max_tracked.max(tracked.iter().count());
    log.max_players = log.max_players.max(players.count());
    if stats.last_camera_frame != log.last_pose {
        if log.last_pose.is_finite() && stats.last_camera_frame.is_finite() {
            let gap = (stats.last_camera_frame - log.last_pose) * 1000.0;
            log.pose_gaps.push(gap);
        }
        log.last_pose = stats.last_camera_frame;
    }
    let span = now - log.since;
    if span < 2.0 {
        return;
    }
    let mut f = std::mem::take(&mut log.frames);
    let mut g = std::mem::take(&mut log.pose_gaps);
    f.sort_by(f32::total_cmp);
    g.sort_by(f32::total_cmp);
    let hitches = f.iter().filter(|&&ms| ms > 50.0).count();
    let mut line = format!(
        "t {now:6.1}s | render {:5.1} fps | frame ms p50 {:5.1} p95 {:5.1} max {:6.1} | hitches>50ms {hitches} | pose {:4.1}/s gap p50 {:5.0} max {:5.0} ms",
        f.len() as f32 / span,
        percentile(&f, 0.5),
        percentile(&f, 0.95),
        f.last().copied().unwrap_or(0.0),
        g.len() as f32 / span,
        percentile(&g, 0.5),
        g.last().copied().unwrap_or(0.0),
    );
    // The shared tracker's view: followed people and seated players (the
    // most in this window), and since the start: bodies held back, people
    // born, tracks dropped as furniture.
    line.push_str(&format!(
        " | tracked {} players {} (held back {}, births {}, furniture {})",
        log.max_tracked,
        log.max_players,
        tracked.held_back,
        tracked.births,
        tracked.furniture_drops
    ));
    log.max_tracked = 0;
    log.max_players = 0;
    // The engine's own camera (DAD_CAMERA): its rate, inference, delay.
    if let Some(camera) = crate::pose::camera_pipeline_stats() {
        line.push_str(" || ");
        line.push_str(&camera);
    }
    log.since = now;
    match log.out.as_mut() {
        Some(file) => {
            let _ = writeln!(file, "{line}");
            let _ = file.flush();
        }
        None => println!("{line}"),
    }
}
