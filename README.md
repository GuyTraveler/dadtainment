# DadTainment

A motion-game console that runs on an Android phone. The phone stands near
the TV with its rear camera facing the room, tracks the players' bodies
with pose models running on the phone's own AI accelerator, and shows
full-body games on the TV over a wired video connection. Works with
Samsung DeX.

This repository holds the engine (Rust, Bevy 0.15), the SDK that games are
written against, and one built-in game, Popcorn Party. The other games
live in the separate
[dadtainment-games](https://github.com/GuyTraveler/dadtainment-games)
repository.

<p align="center">
  <img src="docs/images/popcorn-party.png" alt="Popcorn Party: three players catching popcorn in buckets that follow their hands" width="80%">
</p>

## How it works

- **Camera and pose.** The engine reads the phone's rear ultra-wide camera
  through the NDK Camera2 API and runs a pose model on the accelerator:
  BlazePose for one player and MoveNet MultiPose for two or more, on the
  Snapdragon Hexagon NPU through ONNX Runtime with the QNN execution
  provider; MoveNet on LiteRT (Tensor TPU, GPU or CPU) on other phones.
  Poses are smoothed, mirrored and mapped to stable player slots.
- **Games are sandboxed WebAssembly modules.** A game is a `.dadgame`
  package (a zip of `manifest.json`, `game.wasm` and assets) run by
  wasmtime. Each frame the engine hands the game the players' poses,
  gestures and time; the game answers with changes to a retained 2D or 3D
  scene, text, sounds and spoken lines. A game has no access to the
  camera, the network or the file system: its only host call reads its
  own package's assets.
- **The engine owns everything shared:** seats and joining, the setup
  screen ("Play Card"), the ready check and count-in, the end choice,
  avatars, speech, music, thermal management and the TV output.
- **Rust only.** There is no Java or C in the app: Android's own
  `NativeActivity` loads the Rust library, and Gradle only packages the
  APK with the accelerator runtimes and models.

## Principles

Every game follows these rules (details in `docs/PLAYERS.md`):

- **Positive feedback only.** No ranks, grades, accuracy figures or "MISS",
  and no player-against-player comparison of results. Progress is shared
  and celebrated together.
- **Players are told apart by colour** (Red, Blue, Green, Purple), never by
  number.
- **At most two players per game**, except Popcorn Party (four). A single
  player always gets the full screen.
- **Deliberate joining.** Only someone standing at a playing spot with a
  hand held up joins; people watching from the sofa are never pulled in.
- **On-device processing.** Camera frames are processed in memory on the
  phone and never leave it. The Android app requests no network
  permission (`app/src/main/AndroidManifest.xml` asks only for the camera
  and the music library), so it cannot open network connections. The only
  socket in the engine is a desktop-only UDP listener bound to
  `127.0.0.1` for an optional external pose tracker. Raw frames are written to
  storage only when a developer explicitly starts a recording
  (`--ei record`), and then only to the app's own storage on the phone.

## Supported devices

A phone is supported when it has both a **wired TV output** (Samsung DeX,
Motorola Ready For, Android 16 desktop mode, or DisplayPort over USB-C)
and an **accelerator the engine can use**. Wireless display output adds
too much latency for motion games. `docs/DEVICES.md` has the full table
with measurements.

| Chip family | Pose engine | Status |
|---|---|---|
| Snapdragon 888 and newer 8-series (Hexagon v68+) | ONNX Runtime + QNN on the NPU | Supported (tested: Galaxy S21 FE) |
| Google Tensor G4 (Pixel 9 family) on Android 16 | LiteRT NPU route, NNAPI fallback | Supported (tested: Pixel 9a) |
| Snapdragon 855 / 865 (Galaxy S10, S20 families) | LiteRT on the GPU; Hexagon DSP only in local test builds (see "Qualcomm libraries") | Conditional |
| Tensor G3 / G5, other chips | LiteRT GPU or CPU | Conditional or unsupported |

Requirements: arm64-v8a, Android 11 (API 30) or newer.

On the desktop (Linux, Windows, macOS) the engine runs with a mouse-driven
simulator and bot players. On Windows it can also track players from a
webcam, with pose inference on the GPU through ONNX Runtime and DirectML.

### Setting up the room

- Stand the phone sideways (landscape) with the rear camera facing the
  play area, at about waist-to-chest height, below or above the TV.
- Use a wired USB-C to HDMI hub with power passthrough.
- On Samsung DeX, start the app from the DeX taskbar so it opens on the TV
  and maximise its window. Players stand 2-3 m back so their whole body is
  in view.

## Building from source

There are no prebuilt binaries; build from source.

### Prerequisites

- Rust (stable, edition 2024) via rustup.
- Linux desktop builds need: `pkg-config libx11-dev libasound2-dev
  libudev-dev libwayland-dev libxkbcommon-dev` (Debian/Ubuntu names).
- For the other games: Python 3 and the `wasm32-unknown-unknown` target
  (see the [dadtainment-games](https://github.com/GuyTraveler/dadtainment-games)
  README).
- For Android: the Android SDK, NDK 26.1.10909125, a JDK 17 for Gradle
  (Android Gradle Plugin 8.4, Gradle 8.6 via the wrapper),
  `rustup target add aarch64-linux-android` and `cargo install cargo-ndk`.
  `game.env` sets the SDK paths (defaults: `$HOME/android-sdk` and
  `$ANDROID_HOME/ndk/26.1.10909125`; set `ANDROID_HOME` /
  `ANDROID_NDK_HOME` to override). The shell scripts are bash; on Windows
  run them from Git Bash.

### Desktop (simulator)

```
cargo run --release
```

The mouse moves Red's hands, hold **H** to raise both hands, **2**-**4** add
bot players, **1** makes Red a bot, **Enter** starts. **Escape** opens
the leave menu (Enter then goes back to the launcher).

Useful environment switches (all read in `src/dev.rs` and
`src/modules/mod.rs`):

| Variable | Effect |
|---|---|
| `DAD_GAME=<id>` | Open a game directly instead of the launcher |
| `DAD_AUTOPLAY=<n>` | Play rounds with n bots on their own |
| `DAD_GAMES=<dir>` | Extra game packages to load (default `./games`) |
| `DAD_SCREENSHOT=<png>`, `DAD_SCREENSHOT_AT=<secs>` | Save a screenshot |
| `DAD_PROFILES=<dir>` | Where player profiles and game saves are kept (default `profiles/`) |

Game packages are read from `bundled/games/`. Popcorn Party is checked in
there; build the others with `./pack.sh` in dadtainment-games, which
writes into this repository's `bundled/games/`.

Tests:

```
cargo test --workspace
```

### Android

```
FLAVOR=snapdragon ./buildanddeploy.sh
```

`buildanddeploy.sh` builds the Rust library with `cargo ndk` into
`app/src/main/jniLibs`, copies `libc++_shared.so` from the NDK, runs
`./gradlew assemble<Flavor><Build>`, then installs and starts the APK on
the connected phone (`ADB_TARGET="-s <serial or ip:port>"` picks one). The
APK is written to `app/build/outputs/apk/<flavor>/<build>/`. Both build
types are signed with your own Android debug keystore
(`~/.android/debug.keystore`, which Gradle or Android Studio creates on
first use, or `./setup_env.sh` makes); the repository holds no signing
keys or signing configuration.

- `FLAVOR`: `snapdragon` (default; Hexagon NPU), `tensor` (Google Tensor),
  `generic` (LiteRT GPU/CPU) or `universal` (all engines in one APK).
- `BUILD`: `play` (default; optimised, not debuggable) or `debug`.

`./install.sh` reads a connected phone's chip and installs the matching
APK from `app/build/outputs/apk`, grants the camera permission and prints
the setup steps. `FORCE=1 ./install.sh` installs on an unsupported phone.

The pose models the app uses are checked in under `app/src/qnn/assets`,
`app/src/litert/assets`, `app/src/tensor/assets` and
`app/src/universal/assets`. `tools/npu/README.md` describes how they are
rebuilt from the upstream MediaPipe and MoveNet models.

Developer launch options (pose engine, camera size, debug view,
recording and replay, benchmarks) are passed as intent extras, for example
`adb shell am start -n org.dadtainment.app/android.app.NativeActivity --es game popcorn --ez debug true`.
They are read through `src/platform/host.rs`.

### Qualcomm libraries

This repository contains no Qualcomm binaries.

- **QNN runtime (snapdragon and universal flavours).** Gradle downloads
  `com.microsoft.onnxruntime:onnxruntime-android-qnn` (pinned in
  `gradle/libs.versions.toml`) from Maven Central at build time. It
  depends on `com.qualcomm.qti:qnn-runtime`, which is distributed by
  Qualcomm under the Qualcomm AI Hub Model License, not an open-source
  licence. `app/build.gradle` extracts only the arm64 `.so` files into the
  APK. Review that licence before you distribute an APK you built. The
  `tensor` and `generic` flavours contain no Qualcomm code.
- **Hexagon DSP library (optional, Snapdragon 855/865).** The universal
  flavour can run MoveNet on the Hexagon v66 DSP through TensorFlow's
  Hexagon delegate, which needs Qualcomm's signed
  `libhexagon_nn_skel_v66.so`. It ships in Google's
  `hexagon_nn_skel_v1.20.0.1.run` package under Qualcomm's click-through
  PKLA licence. If you accept that licence, place the library in
  `app/src/hexagon-local/jniLibs/arm64-v8a/` (ignored by git) and the
  universal build packages it; without it these phones use the GPU.

### Windows laptop with a webcam

```
cargo build --release
tools\play_laptop.cmd [camera name or index]
```

This needs Microsoft's ONNX Runtime DirectML build, fetched and verified
by `tools\fetch_onnxruntime.ps1` (into `target\onnxruntime-dml`), and the
float pose models in `tools/pose_onnx`, built as described in
`tools/npu/README.md` ("Laptop models"). Directly:
`DAD_CAMERA=<index or name> cargo run --release`.

### Setup check

`./setup_env.sh --check` reports which of the tools above are missing;
`./setup_env.sh` installs them (apt or dnf, rustup, cargo-ndk, the
Android SDK and NDK, a debug keystore).

## Project layout

```
src/                 the engine
  platform/          Android host (intent options, permissions), device
                     support table, thermal guard, music library
  pose/              pose input: rustpipe/ (camera + NPU/LiteRT/EdgeTPU
                     engines), desktop/ (Windows webcam + DirectML),
                     sim.rs (mouse and bots), udp.rs (external tracker),
                     replay.rs (recordings); smoothing and player slots
  modules/           game packages: wasmtime host, scene protocol,
                     bundled and installed packages
  scene3d/           the 3D tier for games (lit meshes, avatars, bloom)
  seats.rs           who plays: seats, joining, the ready check
  launcher.rs, home.rs  the game selector
  gesture.rs, music.rs, tts.rs, sfx.rs, thermal.rs, ...
  bin/francci_chart.rs  music file -> rhythm charts (desktop tool)
crates/
  dadtainment-sdk/   the game SDK and protocol (Apache-2.0)
  dadtainment-art/   vector shapes shared by the engine and games
  dadtainment-chart/ music analysis: charts and fingerprints
game-modules/popcorn/  Popcorn Party, the built-in game
bundled/             packages shipped inside the app (games, avatar meshes)
assets/              engine sounds, fonts, voice clips, launcher icons
app/                 Gradle packaging: manifest, flavours, models
tools/               model build (npu, hexagon, edgetpu), packers
                     (dadgame), sound and font generators (sfx, fonts),
                     speech pre-rendering (tts), device helpers
docs/                design documents (see below)
```

## Writing a game

A game is a Rust crate built for `wasm32-unknown-unknown` that implements
`dadtainment_sdk::Game` (`new`, `update`) and calls `export_game!`. It ships as
a package built by `tools/dadgame` (`cargo run --release --manifest-path
tools/dadgame/Cargo.toml -- <module dir> <out dir>`).
`game-modules/popcorn` is a complete example; the games repository has
many more.

- `crates/dadtainment-sdk/src/lib.rs`: the API, with a minimal example.
- `docs/PLATFORM.md`: the game contract, packages, devices and the
  avatar service.
- `docs/SETUP.md`: the shared setup screen (Play Card).
- `docs/PLAYERS.md`: seats, joining and who chooses.
- `docs/SDK3D.md`: the 3D tier (scenes, cameras, materials, split screen).
- `docs/SDK-SPEECH.md`: spoken lines and pre-rendered voice clips.
- `docs/SDK-PROFILES.md`: player profiles and per-game saves.
- `docs/GESTURES.md`: the shared gesture library.
- `docs/DEVICES.md`: supported phones and measurements.

## Games

| Game | Where | Players |
|---|---|---|
| Popcorn Party | `game-modules/popcorn` (this repository) | 1-4 |
| 19 more | the [dadtainment-games](https://github.com/GuyTraveler/dadtainment-games) repository | 1-2 |

## Licence

Apache License 2.0 (`LICENSE`), for the code and the original art, sound
and music. Third-party components keep their own licences; they are
listed in `THIRD_PARTY.md`, and `NOTICE` carries the required notices.

This project started from [GameBase](https://github.com/maxfridbe/GameBase)
(Apache-2.0); its Gradle wrapper and parts of the build scripts
(`game.env`, `setup_env.sh`, `increment_version.sh`) come from there.

Samsung and Samsung DeX are trademarks of Samsung Electronics Co., Ltd.
This project is not affiliated with or endorsed by Samsung.
