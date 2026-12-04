//! Speech for games (op::SAY, docs/SDK-SPEECH.md), and the engine's own
//! spoken prompts.
//!
//! A game says a line; the core speaks it from, in order:
//! 1. the game package's **pre-rendered clip** for it (`say/<voice>-<hash>.ogg`,
//!    `dadtainment_sdk::speech::clip_name`), made at build time by
//!    tools/tts (Rust) with a neural voice (Kokoro-82M, Apache-2.0).
//!    Played like any sound: no model on the phone, no heat;
//! 2. on the phone, without a clip, **the phone's own text-to-speech**
//!    (android.speech.tts.TextToSpeech: the system engine, nothing bundled),
//!    a little slower and warmer for children, for dynamic text;
//! 3. on the desktop, without a clip: logged ("say: ...").
//!
//! One line at a time: a new line stops the one being spoken, unless it's
//! queued (SAYF_QUEUE), when it waits its turn. Leaving the game stops it.
//!
//! **Engine prompts** ([`prompt`]): the core's own fixed lines (joining, the
//! pause panel, the end-of-game choice, the camera tip, cooling down), for
//! children who can't read yet. Their clips are embedded with the engine
//! (`assets/say-0-<hash>.ogg`, from tools/tts/engine-lines.txt), with the
//! phone's own speech if one is missing. Never chatty: a prompt speaks once
//! per appearance and not again within its cooldown (20 s or more); it
//! waits for a game's line to finish rather than talking over it (and is
//! dropped if that takes too long); a game's line cuts it short. Gentle:
//! a little quieter than a game's lines.
//!
//! `DAD_SPEECH=off` (the desktop) or the launch option `speech=off` (the
//! phone: `--es speech off`) switches all speech off.

use std::collections::{HashMap, VecDeque};
use std::sync::OnceLock;

use bevy::asset::LoadState;
use bevy::audio::{AudioSink, PlaybackMode, Volume};
use bevy::prelude::*;
use dadtainment_sdk::protocol::op;

use crate::launcher::Mode;

/// The engine's own fixed lines (tools/tts/engine-lines.txt has the same,
/// pre-rendered in the guide's voice).
pub mod lines {
    /// Someone in view, a seat free: how to join.
    pub const JOIN: &str = "Stand on a spot and raise a hand to play!";
    /// A player just joined, by their colour (seat order).
    pub const HI: [&str; 4] = ["Hi, Red!", "Hi, Blue!", "Hi, Green!", "Hi, Purple!"];
    /// The ready check.
    pub const READY: &str = "Everyone raise a hand to start!";
    /// The end-of-game choice.
    pub const END_CHOICE: &str = "What next? Keep playing, or go back?";
    /// The pause panel (back to the games, or to the game's own menu).
    pub const PAUSED: &str = "Paused. Keep playing, or back to games?";
    pub const PAUSED_BACK: &str = "Paused. Keep playing, or go back?";
    /// The camera sees mostly ceiling (home screen).
    pub const TIP_DOWN: &str = "Tip the phone down a little, so we can see you better.";
    /// How to stand (home screen, once a session).
    pub const STAND_BACK: &str = "Stand back, so the camera can see you from head to toe.";
    /// The thermal pause.
    pub const COOLING: &str = "The phone is warm, so we're having a little rest. Back in a minute!";

    /// Every engine line (each has an embedded clip: a test checks).
    pub const ALL: [&str; 12] = [
        JOIN,
        HI[0],
        HI[1],
        HI[2],
        HI[3],
        READY,
        END_CHOICE,
        PAUSED,
        PAUSED_BACK,
        TIP_DOWN,
        STAND_BACK,
        COOLING,
    ];
}

/// Engine prompts: a little quieter than a game's own lines.
const PROMPT_VOLUME: f32 = 0.75;
/// The shortest time before a prompt may be spoken again.
const COOLDOWN_SECS: f64 = 20.0;
/// A prompt waits this long at most for a game's line to finish.
const WAIT_SECS: f64 = 6.0;

/// home.rs's game titles: if an engine prompt is being spoken, wait for it
/// (replacing any title still waiting) rather than cut it short.
pub const AFTER_PROMPT: u8 = 0x80;

/// Speech is on (`DAD_SPEECH=off` / launch option `speech=off` turns it off).
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        #[cfg(target_os = "android")]
        let setting = crate::platform::host::string("speech");
        #[cfg(not(target_os = "android"))]
        let setting = std::env::var("DAD_SPEECH").ok();
        let on = !setting.is_some_and(|s| {
            matches!(
                s.trim().to_ascii_lowercase().as_str(),
                "off" | "0" | "false" | "no"
            )
        });
        if !on {
            bevy::log::info!("tts: speech is off");
        }
        on
    })
}

/// A line being spoken from a clip.
#[derive(Component)]
struct Speaking {
    /// An engine prompt (a game's line cuts it short; titles wait for it).
    prompt: bool,
    /// When it was started (real seconds): a clip that never plays is let go.
    at: f64,
}

enum Line {
    Clip(Handle<AudioSource>),
    Text(String, u8),
}

/// Lines waiting their turn.
#[derive(Resource, Default)]
struct Waiting(VecDeque<Line>);

/// The engine prompts' state.
#[derive(Resource, Default)]
struct Prompts {
    /// The embedded clips, by line.
    clips: HashMap<&'static str, Handle<AudioSource>>,
    /// When each was last spoken (real seconds).
    last: HashMap<&'static str, f64>,
    /// Waiting for quiet, each until a deadline.
    pending: VecDeque<(&'static str, f64)>,
    /// The phone's own speech is (probably) still speaking until then.
    text_until: f64,
}

/// The engine-wide brake on games' chatter. Canned lines played back to back
/// or over and over grate, so a game line that isn't part of a deliberate
/// sequence (`SAYF_QUEUE`) is skipped within [`CHATTER_GAP`] of the last
/// one, and any line is skipped within [`REPEAT_SECS`] of saying the same
/// words. Games should still keep their own lines rare.
#[derive(Resource, Default)]
struct Chatter {
    /// When the last unqueued game line started (real seconds).
    last: Option<f64>,
    /// When each line's words were last spoken.
    said: HashMap<String, f64>,
}

/// The least time between two unqueued game lines.
const CHATTER_GAP: f64 = 8.0;
/// The least time before the same words are spoken again.
const REPEAT_SECS: f64 = 45.0;

impl Chatter {
    fn allow(&mut self, text: &str, now: f64, queued: bool) -> bool {
        self.allow_read(text, now, queued, false)
    }

    /// `read`: a learning read (`SAYF_READ`), which the repeat rule lets
    /// through (the same question comes round again); the gap still holds
    /// for unqueued lines.
    fn allow_read(&mut self, text: &str, now: f64, queued: bool, read: bool) -> bool {
        if !read && self.said.get(text).is_some_and(|&t| now - t < REPEAT_SECS) {
            return false;
        }
        if !queued && self.last.is_some_and(|t| now - t < CHATTER_GAP) {
            return false;
        }
        if !queued {
            self.last = Some(now);
        }
        self.said.retain(|_, t| now - *t < REPEAT_SECS);
        self.said.insert(text.to_string(), now);
        true
    }
}

pub struct TtsPlugin;

impl Plugin for TtsPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<Waiting>()
            .init_resource::<Prompts>()
            .init_resource::<Chatter>()
            .add_systems(Startup, load_clips)
            .add_systems(Update, (next_line, let_go))
            .add_systems(OnExit(Mode::Module), stop_all);
    }
}

/// The embedded file of an engine line's clip: at the top of assets/ (see
/// sfx.rs), `say-0-<hash>.ogg`.
pub fn engine_clip(text: &str) -> String {
    dadtainment_sdk::speech::clip_name(text, dadtainment_sdk::Voice::Guide).replace('/', "-")
}

fn load_clips(assets: Res<AssetServer>, mut prompts: ResMut<Prompts>) {
    for text in lines::ALL {
        prompts.clips.insert(text, assets.load(engine_clip(text)));
    }
}

/// op::SAY: `clip` is the package's clip for the line, if it has one.
pub fn say(
    commands: &mut Commands,
    clip: Option<Handle<AudioSource>>,
    text: &str,
    voice: u8,
    flags: u8,
) {
    let text = text.trim().to_string();
    commands.queue(move |world: &mut World| {
        if text.is_empty() {
            stop(world);
            return;
        }
        if !enabled() {
            return;
        }
        let now = real_now(world);
        if !world.resource_mut::<Chatter>().allow_read(
            &text,
            now,
            flags & op::SAYF_QUEUE != 0,
            flags & op::SAYF_READ != 0,
        ) {
            info!("tts: game line \"{text}\" skipped (too soon after the last, or repeated)");
            return;
        }
        let line = match clip {
            Some(h) => Line::Clip(h),
            None => Line::Text(text, voice),
        };
        if flags & AFTER_PROMPT != 0 && prompt_speaking(world) {
            let mut waiting = world.resource_mut::<Waiting>();
            waiting.0.clear();
            waiting.0.push_back(line);
        } else if flags & op::SAYF_QUEUE != 0 && speaking(world) {
            world.resource_mut::<Waiting>().0.push_back(line);
        } else {
            stop(world);
            start(world, line);
        }
    });
}

/// Speaks one of the engine's own [`lines`] (once per appearance: call it
/// when the words appear). Not within its cooldown of the last time, and
/// never over another line: it waits for quiet, a few seconds at most.
pub fn prompt(commands: &mut Commands, text: &'static str) {
    queue_prompt(commands, text, COOLDOWN_SECS, false);
}

/// [`prompt`] with a longer cooldown (a line that may come and go often).
pub fn prompt_every(commands: &mut Commands, text: &'static str, cooldown_secs: f64) {
    queue_prompt(commands, text, cooldown_secs.max(COOLDOWN_SECS), false);
}

/// [`prompt`] at once, stopping any other line (the whole game has
/// stopped: the thermal pause).
pub fn prompt_now(commands: &mut Commands, text: &'static str) {
    queue_prompt(commands, text, COOLDOWN_SECS, true);
}

fn queue_prompt(commands: &mut Commands, text: &'static str, cooldown: f64, urgent: bool) {
    commands.queue(move |world: &mut World| {
        if !enabled() {
            return;
        }
        let now = real_now(world);
        let p = world.resource::<Prompts>();
        if p.last.get(text).is_some_and(|&t| now - t < cooldown)
            || p.pending.iter().any(|&(t, _)| t == text)
        {
            return;
        }
        world.resource_mut::<Prompts>().last.insert(text, now);
        if urgent {
            stop(world);
            start_prompt(world, text);
        } else if quiet(world, now) {
            start_prompt(world, text);
        } else {
            world
                .resource_mut::<Prompts>()
                .pending
                .push_back((text, now + WAIT_SECS));
        }
    });
}

fn real_now(world: &World) -> f64 {
    world.resource::<Time<Real>>().elapsed_secs_f64()
}

fn speaking(world: &mut World) -> bool {
    world.query::<&Speaking>().iter(world).next().is_some()
        || !world.resource::<Waiting>().0.is_empty()
}

fn prompt_speaking(world: &mut World) -> bool {
    world.query::<&Speaking>().iter(world).any(|s| s.prompt)
}

/// Nothing being spoken or waiting (the phone's own speech by its
/// expected length).
fn quiet(world: &mut World, now: f64) -> bool {
    !speaking(world) && now >= world.resource::<Prompts>().text_until
}

fn stop(world: &mut World) {
    let lines: Vec<Entity> = world
        .query_filtered::<Entity, With<Speaking>>()
        .iter(world)
        .collect();
    for e in lines {
        world.entity_mut(e).despawn_recursive();
    }
    world.resource_mut::<Waiting>().0.clear();
    world.resource_mut::<Prompts>().text_until = 0.0;
    system::stop();
}

fn start(world: &mut World, line: Line) {
    let now = real_now(world);
    match line {
        Line::Clip(h) => {
            let settings = PlaybackSettings {
                mode: PlaybackMode::Despawn,
                volume: Volume::new(1.0),
                ..default()
            };
            world.spawn((
                AudioPlayer::new(h),
                settings,
                Speaking {
                    prompt: false,
                    at: now,
                },
                StateScoped(Mode::Module),
            ));
        }
        Line::Text(text, voice) => {
            world.resource_mut::<Prompts>().text_until = now + speech_secs(&text);
            system::speak(&text, voice, 1.0);
        }
    }
}

/// An engine line: its embedded clip, or the phone's own speech if the
/// clip is missing.
fn start_prompt(world: &mut World, text: &'static str) {
    let now = real_now(world);
    let clip = world.resource::<Prompts>().clips.get(text).cloned();
    let failed = clip.as_ref().is_none_or(|h| {
        matches!(
            world.resource::<AssetServer>().get_load_state(h.id()),
            Some(LoadState::Failed(_))
        )
    });
    match clip.filter(|_| !failed) {
        Some(h) => {
            info!("say: {text}");
            let settings = PlaybackSettings {
                mode: PlaybackMode::Despawn,
                volume: Volume::new(PROMPT_VOLUME),
                ..default()
            };
            world.spawn((
                AudioPlayer::new(h),
                settings,
                Speaking {
                    prompt: true,
                    at: now,
                },
            ));
        }
        None => {
            world.resource_mut::<Prompts>().text_until = now + speech_secs(text);
            system::speak(text, 0, PROMPT_VOLUME);
        }
    }
}

/// About how long the phone's own speech takes over a line (the guide's
/// pace, 0.88).
fn speech_secs(text: &str) -> f64 {
    0.6 + text.chars().count() as f64 * 0.075
}

/// The next waiting line, once the last has finished; then any engine
/// prompt waiting for quiet (unless it waited too long).
fn next_line(
    mut commands: Commands,
    time: Res<Time<Real>>,
    lines: Query<(), With<Speaking>>,
    waiting: Res<Waiting>,
    prompts: Res<Prompts>,
) {
    if !lines.is_empty() {
        return;
    }
    if !waiting.0.is_empty() {
        commands.queue(|world: &mut World| {
            if let Some(line) = world.resource_mut::<Waiting>().0.pop_front() {
                start(world, line);
            }
        });
        return;
    }
    let now = time.elapsed_secs_f64();
    if prompts.pending.is_empty() || now < prompts.text_until {
        return;
    }
    commands.queue(move |world: &mut World| {
        loop {
            let Some((text, until)) = world.resource_mut::<Prompts>().pending.pop_front() else {
                return;
            };
            if now <= until {
                start_prompt(world, text);
                return;
            }
            info!("tts: \"{text}\" not spoken (waited too long for quiet)");
        }
    });
}

/// A clip that hasn't started playing within a few seconds (it never
/// loaded) is let go, so the lines after it aren't held up.
fn let_go(
    mut commands: Commands,
    time: Res<Time<Real>>,
    lines: Query<(Entity, &Speaking), Without<AudioSink>>,
) {
    let now = time.elapsed_secs_f64();
    for (e, s) in &lines {
        if now - s.at > 3.0 {
            commands.entity(e).despawn_recursive();
        }
    }
}

fn stop_all(mut commands: Commands) {
    commands.queue(|world: &mut World| {
        stop(world);
        world.resource_mut::<Prompts>().pending.clear();
        *world.resource_mut::<Chatter>() = Chatter::default();
    });
}

/// The phone's own text-to-speech, on a thread of its own (binding to the
/// engine takes a moment; nothing waits for it).
#[cfg(target_os = "android")]
mod system {
    use std::sync::mpsc::{Receiver, Sender, channel};
    use std::sync::{Mutex, OnceLock};
    use std::time::Duration;

    use jni::objects::{GlobalRef, JObject, JValue};

    use crate::platform::host::with_activity;

    enum Msg {
        Speak(String, u8, f32),
        Stop,
    }

    static TX: OnceLock<Mutex<Sender<Msg>>> = OnceLock::new();

    fn send(m: Msg) {
        let tx = TX.get_or_init(|| {
            let (tx, rx) = channel();
            let _ = std::thread::Builder::new()
                .name("tts".into())
                .spawn(move || run(rx));
            Mutex::new(tx)
        });
        if let Ok(tx) = tx.lock() {
            let _ = tx.send(m);
        }
    }

    pub fn speak(text: &str, voice: u8, volume: f32) {
        send(Msg::Speak(text.to_string(), voice, volume));
    }

    pub fn stop() {
        if TX.get().is_some() {
            send(Msg::Stop);
        }
    }

    fn run(rx: Receiver<Msg>) {
        let mut tts: Option<GlobalRef> = None;
        while let Ok(m) = rx.recv() {
            match m {
                Msg::Stop => {
                    if let Some(t) = &tts {
                        with_activity(|env, _| {
                            env.call_method(t.as_obj(), "stop", "()I", &[]).map(|_| ())
                        });
                    }
                }
                Msg::Speak(text, voice, volume) => {
                    if tts.is_none() {
                        // (A null listener is allowed: speak() reports ERROR
                        // until the engine has bound, so it's tried again.)
                        tts = with_activity(|env, activity| {
                            let null = JObject::null();
                            let o = env.new_object("android/speech/tts/TextToSpeech", "(Landroid/content/Context;Landroid/speech/tts/TextToSpeech$OnInitListener;)V", &[JValue::Object(activity), JValue::Object(&null)])?;
                            env.new_global_ref(o)
                        });
                    }
                    let Some(t) = &tts else { continue };
                    // Warm and unhurried for the guide; brighter for a pet.
                    let (pitch, rate) = if voice == 1 {
                        (1.25f32, 1.0f32)
                    } else {
                        (1.08, 0.88)
                    };
                    for _ in 0..20 {
                        let r = with_activity(|env, _| {
                            env.call_method(
                                t.as_obj(),
                                "setPitch",
                                "(F)I",
                                &[JValue::Float(pitch)],
                            )?;
                            env.call_method(
                                t.as_obj(),
                                "setSpeechRate",
                                "(F)I",
                                &[JValue::Float(rate)],
                            )?;
                            let s = env.new_string(&text)?;
                            let id = env.new_string("dad-say")?;
                            // Gentler engine prompts: KEY_PARAM_VOLUME.
                            let params = if volume < 1.0 {
                                let b = env.new_object("android/os/Bundle", "()V", &[])?;
                                let key = env.new_string("volume")?;
                                env.call_method(
                                    &b,
                                    "putFloat",
                                    "(Ljava/lang/String;F)V",
                                    &[JValue::Object(&key), JValue::Float(volume)],
                                )?;
                                b
                            } else {
                                JObject::null()
                            };
                            // QUEUE_FLUSH (0): a new line replaces the last.
                            env.call_method(
                                t.as_obj(),
                                "speak",
                                "(Ljava/lang/CharSequence;ILandroid/os/Bundle;Ljava/lang/String;)I",
                                &[
                                    JValue::Object(&s),
                                    JValue::Int(0),
                                    JValue::Object(&params),
                                    JValue::Object(&id),
                                ],
                            )?
                            .i()
                        });
                        if r == Some(0) {
                            break;
                        }
                        std::thread::sleep(Duration::from_millis(150));
                    }
                }
            }
        }
    }
}

/// The desktop: lines without a clip are logged.
#[cfg(not(target_os = "android"))]
mod system {
    pub fn speak(text: &str, _voice: u8, _volume: f32) {
        bevy::log::info!("say: {text}");
    }

    pub fn stop() {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use dadtainment_sdk::speech::normalise;

    fn root() -> std::path::PathBuf {
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
    }

    /// Every engine line is in tools/tts/engine-lines.txt (and nothing else
    /// is), and has its pre-rendered clip embedded from assets/.
    #[test]
    fn every_engine_line_has_a_clip() {
        let listed: Vec<String> =
            std::fs::read_to_string(root().join("tools/tts/engine-lines.txt"))
                .expect("tools/tts/engine-lines.txt")
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty() && !l.starts_with('#'))
                .map(normalise)
                .collect();
        let mut wanted: Vec<String> = lines::ALL.iter().map(|t| normalise(t)).collect();
        let mut have = listed.clone();
        wanted.sort();
        have.sort();
        assert_eq!(
            wanted, have,
            "tools/tts/engine-lines.txt and tts::lines::ALL differ"
        );
        for text in lines::ALL {
            let clip = root().join("assets").join(engine_clip(text));
            assert!(
                clip.is_file(),
                "no clip for {text:?} ({}): run cargo run --release --manifest-path tools/tts/Cargo.toml -- tools/tts/engine-lines.txt assets --flat",
                clip.display()
            );
        }
        // No stale clips left behind.
        let names: Vec<String> = lines::ALL.iter().map(|t| engine_clip(t)).collect();
        for f in std::fs::read_dir(root().join("assets")).unwrap().flatten() {
            let n = f.file_name().to_string_lossy().to_string();
            if n.starts_with("say-") && n.ends_with(".ogg") {
                assert!(names.contains(&n), "assets/{n} is no engine line's clip");
            }
        }
    }

    #[test]
    fn clip_names_sit_at_the_top_of_assets() {
        assert!(engine_clip(lines::READY).starts_with("say-0-"));
        assert!(!engine_clip(lines::READY).contains('/'));
    }

    #[test]
    fn games_cannot_chatter() {
        let mut c = Chatter::default();
        assert!(c.allow("Nice throw!", 0.0, false));
        // Back to back: skipped; after the gap: fine.
        assert!(!c.allow("Great hit!", 3.0, false));
        assert!(c.allow("Great hit!", 9.0, false));
        // The same words again soon: skipped, even when queued.
        assert!(!c.allow("Nice throw!", 20.0, false));
        assert!(!c.allow("Nice throw!", 20.0, true));
        assert!(c.allow("Nice throw!", 50.0, false));
        // A deliberate sequence (a question, then its answers) isn't held up.
        assert!(c.allow("seven", 51.0, true));
        assert!(c.allow("eight", 51.5, true));
    }

    #[test]
    fn learning_reads_may_repeat_but_chatter_may_not() {
        let mut c = Chatter::default();
        // A question read aloud, and the same question again soon: both play.
        assert!(c.allow_read("How many?", 0.0, true, true));
        assert!(c.allow_read("How many?", 6.0, true, true));
        // Praise with the same words soon after is still braked...
        assert!(c.allow("Great counting!", 7.0, true));
        assert!(!c.allow("Great counting!", 20.0, true));
        // ...and a read's words said as plain chatter are too.
        assert!(!c.allow("How many?", 10.0, true));
        // An unqueued read still keeps the gap after the last unqueued line.
        assert!(c.allow("Hello!", 30.0, false));
        assert!(!c.allow_read("Find the star!", 32.0, false, true));
        assert!(c.allow_read("Find the star!", 32.0, true, true));
    }
}
