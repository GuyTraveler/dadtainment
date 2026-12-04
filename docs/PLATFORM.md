# Platform: several games, several devices, one package

DadTainment grows from one game on one phone into a small motion-game
console: a launcher with several games, running on several phones (and the
desktop and browser), installed as one app. This is the plan and the
reasoning.

## 1. Layers

```
+------------------------------------------------------------------+
| Games          .dadgame packages (WebAssembly + assets):          |
|                Popcorn Party, Francci; bundled or installed       |
+------------------------------------------------------------------+
| Module host    wasmtime (Cranelift, cached native code), the      |
|                retained-scene protocol (crates/dadtainment-sdk)       |
+------------------------------------------------------------------+
| Launcher       game selector (hover-and-hold), back to it from    |
|                any game                                            |
+------------------------------------------------------------------+
| Core services  Players (pose tracking, players keep their slots),  |
|                hover buttons, player fingerprint and avatars,     |
|                vector art, outlined text, sound and music, the    |
|                music import + chart engine, rendering (single     |
|                pass, render scale, thermal anti-aliasing),        |
|                thermal levels, debug view, dev tools              |
+------------------------------------------------------------------+
| Pose sources   Android camera + pose engine (per device, below),  |
|                desktop webcam (UDP), simulator (mouse + bots)     |
+------------------------------------------------------------------+
```

Games see only what the protocol gives them (players, gestures, buttons,
music positions, the players' fingerprints, the thermal level, start
options) and draw by commands, so a game written once runs on every device
and platform, and can be installed or updated without a new app.

### Game contract (crates/dadtainment-sdk)
- A package is a zip: `manifest.json` (id, title, subtitle, protocol
  version), `game.wasm` (exports `dp_update` etc. via `export_game!`) and
  its assets. `tools/dadgame` builds one (`cargo run --release --manifest-path
  tools/dadgame/Cargo.toml -- <module dir> <out dir>`; `--list <package>`
  shows what is inside).
- Each frame the core writes one input block into the module's memory and
  calls `dp_update`; the module answers with a command buffer (meshes
  uploaded once, nodes spawned once then moved, text, buttons, sounds,
  music, avatar requests). Nothing of an idle game runs.
- **The end of a game** (2026-11-15: at the end, players must actively
  choose to keep playing or go back):
  every game calls `ctx.game_over()` once when its celebration has had
  its moment; the core shows the same choice in every game (KEEP PLAYING,
  GO BACK home), hides the game's own buttons meanwhile and holds a ready
  check back. `ctx.keep_playing()` is then true for a frame (play again,
  or the next level; a ready check the game had on passes at once, so
  `ctx.all_ready()` follows). A game that leaves its results by itself
  (autoplay, a key, a timeout) calls `ctx.game_over_clear()`; starting a
  round (SEATS_ROUND) clears it too. Spooky Party keeps its own three
  buttons instead (PARTY AGAIN, PICK ANOTHER, GO BACK).
- Shared conventions: hover-and-hold buttons, a "Games" button, no grades
  or negative feedback (family play), poses that never resemble a salute.
- Core services games ask for rather than build: avatars by type (the
  avatar service, 7e), the players' own music and its charts
  ("user:music", "user:v2:<level>", "user:fingerprint"), thermal level.
- **Players joining and leaving** (2026-11-09: a game started with one
  player didn't switch to two until something in play happened to update
  it). The core applies a seat taken or given up
  at once: the player is in `ctx.player(slot)` that very frame, and
  `ctx.players_changed()` (FLAG_PLAYERS_CHANGED) is true in it. Every game
  whose layout depends on how many play (alone full screen, two side by
  side, lanes, stations) does this, in every state:
  1. each frame, `if ctx.players_changed() || ctx.player_count() != self.count`
     (the second for an older core), note the new count;
  2. on the title, in the lobby, during a count-in and between turns,
     re-lay out at once;
  3. mid-round, at the first safe moment the game has (between points, a
     frame's end, the next note), never waiting for a play event of the
     new player's (a catch, a throw) to notice them;
  4. start a round on `ctx.all_ready()`: the core's ready check now waits
     for anyone about to join ("Waiting for Blue..."), so a round rarely
     needs to change layout at all.
- **Steering by turning** (`dadtainment_sdk::Turning`, `Body::turn`): a
  player's turn on the spot, -1 (their left, the screen's left) .. 1
  (their right) at 50 degrees, from the shoulders' narrowing for the
  torso's height (how much) and the nose against the shoulders' and ears'
  middles and the far side going out of sight (which way). Keep one
  `Turning` per seat: `update(&body, dt)` each frame (it learns that
  player's neutral facing the TV, smooths over 0.15 s, reads 0 within a
  dead zone of 0.1), `reset()` when the seat's player changes,
  `calibrate(&body)` at a moment they surely face the TV (a round's
  start). `Body::turn()` is one uncalibrated look; `Body::turn_cues()`
  gives the evidence for overlays. Use it for direction (headings, lanes),
  not for a lean.

### Why modules (Option B) rather than compiled-in games
- Games install and update without an app release; the core stays one
  APK per accelerator family.
- Performance: a busy frame costs 6.6 us in wasmtime vs 10.9 us native on
  the S21 FE (Cranelift native code; the interpreter wasmi was 76 us);
  start-up 5 ms from the compiled cache. Everything heavy stays native in
  the core. Whole-game A/B on the phone: section 3.
- The core keeps one camera/NPU session, warmed up once; switching games
  is instant.

## 2. Devices: pose engines by capability

The game side is the same everywhere; what changes per device is how poses
are made. The pose pipeline (`src/pose/rustpipe`) picks an engine at
start-up by probing, not by model name:

| Device class | Accelerator | Engine | Status |
|---|---|---|---|
| Snapdragon (e.g. Galaxy S21 FE, Hexagon v68+) | NPU via ONNX Runtime QNN | BlazePose (1) / MoveNet (2+) w8a16 | shipping |
| Google Tensor (e.g. Pixel 9a, G4) | TPU via LiteRT's NPU route (CompiledModel + Google Tensor dispatch, a model compiled per chip), else NNAPI, else the direct EdgeTPU engine (vendor TPU runtime, code compiled per chip; also taken when it beats LiteRT's pick), else GPU | MoveNet MultiPose heads (LiteRT) | Pixel 9a: NPU route 3.7 ms run, 5 ms latency, half NNAPI's skin warming; direct EdgeTPU 3.7-4.1 ms run, 5-7 ms latency |
| Other Android | GPU (OpenCL, else OpenGL), else CPU | MoveNet MultiPose heads (LiteRT) | shipping fallback (S21 FE GPU as a stand-in: 15-19 ms, 30 fps) |
| Windows laptop / PC | GPU via ONNX Runtime DirectML (else CPU), webcam via Media Foundation, in the engine (`src/pose/desktop`, `DAD_CAMERA`) | BlazePose (1) / MoveNet (2+), float models | new (RTX 3060 Laptop + C920: see `src/pose/desktop/mod.rs`) |
| Browser | simulator only | - | shipping |

Each APK flavor carries one engine family's runtime and models (section
3); the Rust side loads whichever is present (`auto`: the NPU engines,
else LiteRT). The LiteRT engine (`rustpipe/litert.rs`) picks its accelerator at
start-up: the CPU first as the reference, then the NPU route (where the
build has a model compiled for the phone's SoC; preferred when within
1.5 ms of the fastest, as it runs cooler), NNAPI and the GPU; each that
loads must reproduce the CPU's centre and keypoint logits on a fixed noise
image (within 1.0) and is timed; the fastest accurate one wins. The choice,
timings and differences are logged (`LiteRtEngines`).

### Rust only (no Java, no C)
GameBase's own primary Android path has no Java; DadTainment's camera
and engine host started in Java (~4.7k lines) and moved to Rust in
stages, each measured against the Java path on the phone first. The
repository now has no Java or C:

1. The per-frame path: NDK camera (the camera's own exposure), NEON YUV
   conversion, ONNX Runtime + QNN via `ort`, BlazePose for one player and
   MoveNet for several (7c.7, 7c.8).
2. The thermal guard, music decoding, device check (`src/platform`, 7c.9).
3. The host (7c.10): Android's own `android.app.NativeActivity` runs the
   library; `src/platform/host.rs` reads the launch options from the
   Intent through JNI, keeps the screen on, asks for permissions (polling
   `checkSelfPermission`), and ends the process with the activity. The
   render scale is set on the native window (`render_scale.rs`); music
   comes from the phone's library, picked in game (`music_picker.rs`).
4. The LiteRT and EdgeTPU engines and the test tools (replay, recording,
   result logs, NPU bench, TPU probe) (7c.11); the EdgeTPU engine in game,
   with TPU code compiled per chip by `tools/edgetpu/compile.sh` (7c.14).
5. **Packaging:** Gradle stays, as a packager with no Java sources
   (flavors, signing, `uses-native-library`, the engines' `.so` files
   taken out of their AARs). `android:hasCode` stays `"true"` (an empty
   APK classes file): Android links `uses-native-library` libraries (the
   NPU's FastRPC, OpenCL) only for apps with code (7c.10). cargo-apk
   (GameBase's Path A) is deprecated in favour of xbuild.

Not possible without Java, and dropped: hiding the navigation bar (needs
the UI thread; DeX shows none on the TV) and the system file picker (its
answer comes back through an activity callback).

### The LiteRT model
`tools/npu/movenet/build_movenet.sh` step 8 builds it from the same cut
graph as the NPU model, so both engines decode identically
(`src/pose/movenet_float.rs` decodes its float NHWC heads as the NPU's are):

| Version (S21 FE, quad4 replay, 4 players) | Accelerator | Inference | PCK@0.1 |
|---|---|---|---|
| Google's TFLite (dynamic shape, in-graph decode) | CPU only (delegates refuse it) | 108-133 ms | - |
| Heads, NPU rewrites kept (Resize as conv) | CPU only (delegates fail to prepare) | ~96 ms | - |
| Heads, float16 weights | GPU, weights left on the CPU (146 DEQUANTIZE) | ~36 ms | - |
| Heads, float32 weights | GPU float16 | ~25 ms | **12.6%** (wrong) |
| Heads, float32 weights | GPU float32 | ~29-35 ms | 92.0% |
| + `onnx-edit fp16-rescale` (shipped) | GPU float16 | ~25 ms | 91.8% |
| + `onnx-edit fp16-rescale` | CPU (2 threads) | ~100 ms | 91.8% |

(For comparison the NPU MoveNet: 8.4 ms, 91.8%.) `onnx-edit fp16-rescale`
divides the two depthwise convolutions whose outputs reach ~1400 and
~4600 by a power of two and multiplies the following 1x1 convolutions'
weights by it (exact; no activation in between): the GPU's float16
kernels overflowed on them, although float16 storage itself (emulated on
the PC) was fine. The 25 ms is measured while the game renders on the
same GPU; with the game idle it is ~18 ms (30 fps camera, ~20 ms latency).

### Per-device thermal profile
`src/platform/thermal_guard.rs` turns Android's thermal status and (strict profile)
its 30-second headroom forecast into a level for the game
(`src/thermal.rs`): **eased** (anti-aliasing 4x -> 2x) and **paused**
(camera and pose engine stopped, game time and music frozen under a
"Cooling down" card, one frame a second, until the phone has cooled). A
level is entered at once and left only after a minute or more below it.

| Profile | Devices | Ease at | Pause at | Recover after |
|---|---|---|---|---|
| standard | every phone (Android: moderate = "UX not largely impacted", severe = "largely impacted") | status 2 | status 3 | 60 s |
| strict | opt-in only | status 1 or headroom 0.75 | status 2 or headroom 0.9 | 90 s |

`--es thermal strict` selects the cautious profile (the Pixel 9a's until
2026-10-26: docked and charging, its forecast eased the game at status 0,
which is what exposed the 2x-AA crash). Easing turns anti-aliasing down
to 2x where the GPU supports it, else off (Mali: 1x/4x only). The pause is the real protection: easing
the graphics saves only part of the heat (the measured split: camera,
rendering and DeX composition ~3/4, the pose engine ~1/4).

## 3. Packaging and installation

### Android
- **One APK per accelerator family**, from Gradle product flavors:
  `snapdragon` (ONNX Runtime QNN + NPU models), `tensor` (LiteRT + its
  model; the TPU's EdgeTPU library is the phone's own), `generic` (LiteRT,
  for its GPU; today the same files as `tensor`). Each carries only the runtime and
  models it can use (the QNN runtime and models are ~40 MB that a Pixel
  can never run). A `universal` flavor bundles all of them for sharing one
  file.
- **Installer script** (`install.sh`; Git Bash on Windows): takes the one
  phone adb lists (USB or wireless debugging) or a serial, checks it is
  arm64 with Android 11+, reads its SoC (`ro.soc.manufacturer`:
  QTI -> snapdragon, Google -> tensor, else generic), installs that
  flavor's APK (or the universal one if only that is present), grants the
  camera permission, and prints the TV / DeX setup steps. `FLAVOR=...`
  overrides the choice. For people without adb: the universal APK,
  sideloaded.

  | Flavor | APK size (play build) |
  |---|---|
  | generic | 55 MB (was 81 with MediaPipe) |
  | tensor | 55 MB (was 103) |
  | snapdragon | 94 MB (was 142) |
  | universal | 116 MB (was 164) |
- **Games:** `bundled/games/*.dadgame` ship in the APK's assets (stored
  uncompressed, read through the AssetManager). Installed packages live in
  the app's external files, `files/games/*.dadgame` (adb push or a file
  manager; private to the app on Android 11+), and replace a bundled game
  with the same id, so games update without an app release. Compiled
  native code is cached per package hash in `files/games/.compiled`.
  `--es game <id>` opens a game at launch, `--es gameargs "k=v ..."`
  passes it start options. There are no built-in games: Popcorn Party and
  Francci were moved out of the core into packages after a whole-game A/B
  on the S21 FE against the native build (a busy frame took 6.6 us in
  wasmtime vs 10.9 us native).
- The core's own assets (fonts, sounds) are embedded in the native
  library and no longer also copied into the APK's assets (that stored
  18 MB twice). Francci's music is inside its package; players' own music
  is imported at runtime (the chart engine runs on the phone).

### Desktop and browser
- Windows/Linux/macOS: the existing GameBase packaging (zip with the
  binary and assets; macOS `.app`). The webcam helper is optional.
- Browser: the static site build, simulator input.

## 4. Order of work

1. Split the code: shared vs Popcorn Party, add `Mode` and the launcher,
   gate and scope Popcorn Party. Validate both platforms (no behaviour or
   performance change in the game).
2. Francci (second game) on the platform.
3. Device profiles and the engine probe; the Tensor path, first tested on
   the Samsung's GPU as a stand-in, then on a real Pixel 9a
   under the strict thermal profile.
4. Gradle flavors and the installer script.
5. Bevy upgrade trial, measured.

## 5. The avatar service

Games ask for avatar *types*; the core draws them. Each player has one
identity, the fingerprint (pose/looks.rs) and its
identity seed, stable all session, and it dresses every type.

### Types and the game API

| id | name | drawn by |
|---|---|---|
| 0 | cartoon (Popcorn's) | 2D, src/avatar.rs |
| 1 | dancer | 2D |
| 2 | mannequin | 2D |
| 3 | neon_suit: dark gloss suit, glowing lines, visor | 3D, src/avatar3d/ |
| 4 | comic_ink: ink outline, flat tones, halftone | 3D |
| 5 | chrome: liquid metal mirroring the stage | 3D |
| 6 | crystal: faceted glass, inner glow | 3D |
| 7 | particle_swarm: the body as glowing beads | 3D |
| 8 | shadow_dancer: black silhouette, bright rim | 3D |

- `Ctx::avatar_type(&[op::AVATAR_NEON_SUIT, op::AVATAR_SHADOW_DANCER, ...])`
  (op `AVATAR_TYPE`, 24): the types a game allows, in order of
  preference. Each player is drawn in the first. Declare the same list in manifest.json
  (`"avatars": ["neon_suit", "shadow_dancer"]`) to have it from the first
  frame.
- `Ctx::avatar_style(u8)` (op 23) still works: one 2D type.
- `Ctx::avatar_view(back)` (op 25): the players seen from behind (a
  runway), same screen placement, so hands still line up.
- `Ctx::avatar_detail()`: the current detail level (5..1; 0 from an older
  core), for games that scale their own effects with it.
- Everything resets when a game ends. The core alone decides the detail.

### The 3D types

- One rigged CC0 character: Quaternius "Universal Base Characters" (CC0
  1.0), male and female, 65 joints, about 9k vertices each, four
  hairstyles. tools/avatar-pack (Rust) packs them into bundled/avatar in a
  compact format (positions, normals, one UV set, four joint weights, a
  body group per vertex; 512 px body and 256 px hair textures). It also
  tailors the clothes offline (curves smoothed into fabric) and adds a
  visor. 1.8 MB, 2.9 MB of library growth with the code.
- Drawn inside the 2D scene's single render pass (single_pass.rs): a
  `Material2d` skins the mesh on the GPU and squashes its depth into the
  player's avatar layer, so it sorts with each game's art like the 2D
  avatars. No 3D pipeline, no extra pass or render target, no PBR or glTF
  stack. The pose (65 joint matrices, hand trails) goes into a storage
  buffer per player, written in place every frame; the material itself
  changes only when the look or level does.
- Posing (rig.rs): every tracked joint lands where the tracker saw it;
  depth comes from foreshortening; the trunk follows shoulders and hips,
  the head the eyes and nose. It uses the tracker's smoothed and predicted
  joints: no added latency, pose rate unchanged (30 Hz).
- The fingerprint dresses it: shirt, trousers or shorts, sleeves, skin,
  hair colour and length; the seed picks the body, hairstyle and shoes.

### Detail levels (the core's thermal governor)

| level | drawn |
|---|---|
| L5 | everything: hand light trails, see-through crystal, 6000 swarm beads, theme pieces |
| L4 | no trails, crystal opaque, 4000 beads, theme pieces |
| L3 | no theme pieces, 2500 beads (comic ink keeps outline and halftone) |
| L2 | no ink outline, halftone or thin-film; 1500 beads |
| L1 | flat colour with a rim, no hair: the cheapest |

thermal.rs `avatar_ceiling` turns Android's thermal status and its 30 s
headroom forecast (from ThermalGuard every 5 s) into a ceiling: 5 cool;
3 at "light" or a forecast of 0.75; 2 at "moderate" or 0.9; 1 at
"severe" or while paused. The level drops to the ceiling at once and
climbs back one step after 60 s cool. Sessions start at L4
(`START_LEVEL`: with the heaviest type, 4 players stayed within thermal
status 2 for 8 minutes on the S21 FE).
Test switches: `--ei avatardetail N`, `--es avatar <type>`,
`--ez avatarback true` (desktop: `DAD_AVATAR`, `DAD_AVATAR_DETAIL`,
`DAD_AVATAR_BACK`).

### The avatar section (removed)

The avatar studio (likeness scan, personalities) and the avatar creator
(styles, themes, hats, glasses, colours) were removed on 2026-11-16
The family profiles and game saves
they shared now live in `src/profiles/` (docs/SDK-PROFILES.md). Every 3D
body is built masculine unless something chooses (`avatar3d::chosen_body`,
a hook with no UI); the build is never inferred from the camera.

### The 3D-scene avatar (op AVATAR3D)

The 3D games draw each player as the **Cartoon** body, chosen on
2026-11-17, for now. The old sculpted SDF body was deleted the same day.

- **Where it lives.** src/scene3d/avatar.rs runs the service: ops, lift,
  smoothing, bones, materials, bake cache, joints out, attachments.
  src/scene3d/avatar2/ models the body: kit.rs (analytic quad-grid
  primitives), face.rs, gear.rs, cartoon.rs and finish.rs.
- **The bake.** Once per player, style and baked finish, on a worker
  thread: about 6–7k triangles in 1–2 ms (the SDF body was about 19k
  triangles in about 840 ms). One draw and one material, plus the outline
  hull and contact shadow.
- **Skinning.** GPU-skinned to 12 joints: the 10 bones and two feet that
  stay level. The pose is conformed to the body's own bone lengths.
- **The look.** Player colour on the shirt; skin and hair colour from the
  camera's sampling (pose/looks.rs), locked after joining. Masculine
  unless `Dress::body` says feminine.
- **Gear.** Only the games' gear: hiker (a pack), flyer, painter, boxer.
- **Finishes** (AV3F_*: realistic, comic, low-poly, starlight, neon,
  blocky) are shaded by avatar_rim.wgsl. Low-poly and blocky are also
  baked as real facets and squared parts.
- **Switch.** `--ei av3next 1|2` (desktop: `DAD_AV3_NEXT`) draws the
  Toy or Mannequin designs, kept for a later revisit; anything else gives
  Cartoon.
- **Desktop helpers:**
  - `DAD_AV3_POSE=stand,up,squat,throw` holds test poses per slot;
  - `DAD_AV3_CLOSE=<m>[,<slot>]` brings the camera close to an avatar;
  - `DAD_AV3_BODY=m|f` sets the build.
