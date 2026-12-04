//! Sound effects and music (synthesized by tools/sfx, `sfx sounds`).
//! One-shot effects despawn when done; the popper's motor hum and the
//! music loop are long-lived entities whose volume is set per screen.

use bevy::audio::Volume;
use bevy::prelude::*;

#[derive(Resource)]
pub struct Sounds {
    pub pops: [Handle<AudioSource>; 3],
    pub catch: Handle<AudioSource>,
    pub golden: Handle<AudioSource>,
    pub combo: Handle<AudioSource>,
    pub beep: Handle<AudioSource>,
    pub go: Handle<AudioSource>,
    pub whistle: Handle<AudioSource>,
    pub cheer: Handle<AudioSource>,
    pub fanfare: Handle<AudioSource>,
    pub join: Handle<AudioSource>,
    pub tick: Handle<AudioSource>,
    hum: Handle<AudioSource>,
    music: Handle<AudioSource>,
    home: Handle<AudioSource>,
}

/// The popper's motor hum (spawned while it runs).
#[derive(Component)]
struct Hum;

#[derive(Component)]
struct Music;

#[derive(Component)]
struct HomeTheme;

/// Wanted loudness of the looping sounds (0 = off).
#[derive(Resource, Default)]
pub struct Loops {
    pub hum: f32,
    /// The games' ambient music (op::AMBIENT; Popcorn's loop).
    pub music: f32,
    /// The system's own theme: the home screen and the avatar creator
    /// (tools/sfx, `sfx home`).
    pub home: f32,
}

/// The home theme's level: it is denser than Popcorn's loop (about 2.5x
/// its average level), so it plays quieter to sit at the same loudness.
pub const HOME_LEVEL: f32 = 0.12;

pub struct SfxPlugin;

impl Plugin for SfxPlugin {
    fn build(&self, app: &mut App) {
        // Loaded at build time: the first screen's OnEnter runs before any
        // Startup system.
        let sounds = load(app.world().resource::<AssetServer>());
        app.init_resource::<Loops>()
            .insert_resource(sounds)
            .add_systems(Update, update_loops);
    }
}

fn load(assets: &AssetServer) -> Sounds {
    // Assets sit at the top of assets/: bevy_embedded_assets records the
    // paths with the build machine's separator, and a Windows-built APK's
    // "sounds\pop1.wav" is not found on Android.
    let s = |name: &str| assets.load(format!("{name}.wav"));
    Sounds {
        pops: [s("pop1"), s("pop2"), s("pop3")],
        catch: s("catch"),
        golden: s("golden"),
        combo: s("combo"),
        beep: s("beep"),
        go: s("go"),
        whistle: s("whistle"),
        cheer: s("cheer"),
        fanfare: s("fanfare"),
        join: s("join"),
        tick: s("tick"),
        hum: s("hum"),
        music: s("music"),
        home: s("home"),
    }
}

/// Plays a one-shot sound.
pub fn play(commands: &mut Commands, sound: &Handle<AudioSource>, volume: f32) {
    if muted() {
        return;
    }
    commands.spawn((
        AudioPlayer::new(sound.clone()),
        PlaybackSettings::DESPAWN.with_volume(Volume::new(volume)),
    ));
}

fn update_loops(
    mut commands: Commands,
    sounds: Res<Sounds>,
    loops: Res<Loops>,
    hum: Query<(Entity, Option<&AudioSink>), With<Hum>>,
    music: Query<(Entity, Option<&AudioSink>), With<Music>>,
    home: Query<(Entity, Option<&AudioSink>), With<HomeTheme>>,
) {
    if !loops.is_changed() {
        return;
    }
    fn apply<M: Component>(
        commands: &mut Commands,
        existing: Option<(Entity, Option<&AudioSink>)>,
        volume: f32,
        sound: &Handle<AudioSource>,
        marker: M,
    ) {
        match existing {
            Some((entity, _)) if volume <= 0.0 => commands.entity(entity).despawn(),
            Some((_, Some(sink))) => sink.set_volume(volume),
            Some((_, None)) => {}
            None if volume > 0.0 => {
                commands.spawn((
                    marker,
                    AudioPlayer::new(sound.clone()),
                    PlaybackSettings::LOOP.with_volume(Volume::new(volume)),
                ));
            }
            None => {}
        }
    }
    let gain = if muted() { 0.0 } else { 1.0 };
    apply(
        &mut commands,
        hum.iter().next(),
        loops.hum * gain,
        &sounds.hum,
        Hum,
    );
    apply(
        &mut commands,
        music.iter().next(),
        loops.music * gain,
        &sounds.music,
        Music,
    );
    apply(
        &mut commands,
        home.iter().next(),
        loops.home * gain,
        &sounds.home,
        HomeTheme,
    );
}

/// Audio switched off for a benchmark (see render_exp.rs).
fn muted() -> bool {
    crate::render_exp::RENDER_EXP.load(std::sync::atomic::Ordering::Relaxed)
        & crate::render_exp::NO_AUDIO
        != 0
}
