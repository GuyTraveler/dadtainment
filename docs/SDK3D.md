# The 3D tier: SDK ops 32–60

The 3D tier lets a game module (`.dadgame`) draw a lit, shadowed, post-processed 3D scene. Four games were chosen to use it: Splat Squad, Neon Knockout, Skybound and Lost Temple. Each of their designs listed its own ops; this document merges them into one set.

The tier is **additive**:
- The protocol stays at version 1.
- Ops 1–31 are unchanged, and 2D games run as before.
- New input fields are appended to the end of the input block.

The game-side API is in `crates/dadtainment-sdk/src/scene3d.rs` (`Ctx::scene3d`, `Ctx::mesh3d` and so on). This document is the wire reference and the WGSL contract.

## How it fits together

```
 game module ──ops──▶ core
                      ├─ VIEW3D cameras ──▶ their textures (reflection, low-res passes)
                      ├─ main 3D camera ──▶ HDR scene at render_scale (720p on a 1080p TV)
                      │                     bloom ▸ tone map
                      └─ 2D camera (TV resolution)
                           ├─ upscale + sharpen + grade + vignette quad (the 3D scene)
                           ├─ the game's 2D nodes: text, HUD (ops 1–31)
                           └─ the core's seats, chips and panels
```

- **One 3D camera.** It covers the full screen, with no split views, as the house rules require.
- **The 2D layer stays native.** The game's 2D nodes still draw at the TV's resolution, on top of the 3D scene.
- **Players.** With 3D avatars (`AVATAR3D`) or cut-outs (`PLAYER_CARD`) on, the core's 2D avatars are hidden.
- **Conventions:**
  - 3D units are **metres**, +Y up, right-handed.
  - Cameras and lights look down their local **−Z**.
  - Colours on the wire are **linear** RGBA f32 ×4. The SDK's `Color` is built from sRGB, as before.
  - Quaternions are `x y z w`.
- **Capability check.** Before sending any 3D op, a game checks `ctx.has_3d()` (`FLAG_3D` in the input flags), and before split screen (op 66) `ctx.split3d_available()` (`FLAG_SPLIT3D`). An older core stops reading a frame's commands at the first op it doesn't know.

## Ops

All ops are little-endian, like ops 1–31.
- `str` is a u32 length followed by UTF-8 bytes.
- `vec3` is 3 × f32, `quat` is 4 × f32, `col` is 4 × f32 (linear).
- Ids are the game's own: one counter for nodes, meshes, materials and textures (`Ctx::id`).
- Node ids are shared with the 2D nodes, so `VISIBLE` (4) and `DESPAWN` (6) work on 3D nodes and lights too.

### Scene, camera, light and post

| # | Op | Payload | Semantics |
|---|---|---|---|
| 32 | `SCENE3D` | on u8, msaa u8 (1/2/4), render_scale f32, sharpen f32, clear col | Turns the 3D scene on or off. **render_scale** is the 3D target's size relative to the TV, 0.5–1.0. 0 means the device default: 0.667, which is 720p on a 1080p TV; less while the phone is warm. **sharpen** (0–1) is the upscale's adaptive sharpening. Sending it again changes the settings. |
| 33 | `CAMERA3D` | pos vec3, rot quat, fov_y_deg f32, near f32, far f32, layers u32 | The main camera. Send it every frame for a chase camera. **layers** is the render-layer bits it draws; 0 means bit 0. It also ends a split screen: back to this one camera, full screen. |
| 66 | `CAMERA3D_VIEW` | index u8, rect [f32;4], then `CAMERA3D`'s fields | Split screen: one of up to `MAX_VIEWS3D` (4) main cameras, drawing in **rect** (x, y, w, h as fractions of the screen, y down from the top). See "Split screen" below. Check `FLAG_SPLIT3D` first. |
| 34 | `AMBIENT3D` | col, brightness f32 | Ambient light (Bevy `AmbientLight`). |
| 35 | `FOG3D` | mode u8, col, sun_col, sun_exponent f32, a f32, b f32 | Distance fog. Modes: `FOG_OFF`, `FOG_LINEAR` (a = start, b = end), `FOG_EXP` and `FOG_EXP2` (a = density), `FOG_ATMOSPHERIC` (a = extinction, b = inscattering). **sun_col** (alpha = strength) is the directional glow toward the sun. Shader materials get fog too, unless they set `MATF_NO_FOG`. |
| 36 | `POST3D` | tonemap u8, exposure_ev f32, bloom f32, bloom_boost f32, bloom_threshold f32 | Tone mapping: `TONEMAP_NONE`, `REINHARD`, `ACES`, `AGX`, `TONY` (the default) or `BLENDER`. **bloom** is the intensity: 0 is off, 0.15 is natural, 0.3+ is neon. |
| 37 | `GRADE3D` | lift vec3, gamma vec3, gain vec3, contrast f32, saturation f32, vignette f32, vignette_softness f32, tint vec3 | The colour grade, applied in the upscale pass (no extra pass). In display space: `gain·(x + lift·(1−x))^(1/gamma)`, then contrast around 0.5, saturation, `× tint`, then the vignette (strength and softness). |
| 49 | `LIGHT3D` | id u32, parent u32, kind u8, col, intensity f32, range f32, radius f32, inner_deg f32, outer_deg f32, shadows u8, shadow_distance f32, pos vec3, rot quat | A light **node**: move it with `TRANSFORM3D`, hide it with `VISIBLE`, remove it with `DESPAWN`. Kinds: `LIGHT_SUN` (lux; **shadows** is the cascade count 0–2; **shadow_distance** in metres), `LIGHT_POINT` and `LIGHT_SPOT` (lumens, range, radius; shadows 0/1, which are expensive on the phone). |

### Split screen (`CAMERA3D_VIEW`)

Two (or more) players can each get their own main camera in their own part of the screen, all drawing the one scene. Index 0 is the main camera (the one `CAMERA3D` sets); indices 1..3 are more main cameras drawn after it into the same 3D picture, so the present pass, the grade and the 2D layer on top work as before.

```rust
if ctx.split3d_available() {
    // Red's chase camera on the left half, Blue's on the right.
    ctx.camera3d_split(&left_cam, &right_cam);
    // The same as:
    // ctx.camera3d_view(0, &left_cam, [0.0, 0.0, 0.5, 1.0]);
    // ctx.camera3d_view(1, &right_cam, [0.5, 0.0, 0.5, 1.0]);
} else {
    ctx.camera3d(&shared_cam);
}
// Back to one camera, full screen (the others are removed):
ctx.camera3d(&shared_cam);
```

- **Rects** are fractions of the screen: x, y, w, h, with y down from the top. They may change every frame, so a divider can slide (Skybound's split as the flyers drift apart, for example). Each camera's picture takes its rect's aspect, so keep `fov_y_deg` the same and its view simply gets narrower. A rect with w or h at 0 turns that camera off.
- **Each camera gets** its own shadow cascades (Bevy computes them per view), the scene's fog, bloom, exposure, tone mapping and MSAA. The first camera clears the picture; the others draw over it in their own parts.
- **Cost.** The scene is drawn once per camera: two halves cost about twice the 3D work of one full screen (fewer pixels each, but the same draws, the same shadow pass per view). Lower the quality tier while split; Mech City caps itself at Medium.
- **Following views (`VIEW3D`, `VIEW_FOLLOW` and `VIEW_MIRROR`)** follow camera 0 by default. A view's flags bits 4-5 (`VIEWF_CAMERA`, SDK `View::camera`) pick the camera it follows; its texture (with `scale`) is then of that camera's part of the screen, so it has that part's shape and aspect; the width goes in steps of 1/16 of the screen, so a sliding divider reallocates it only a few times (about eight over a slide), never while the split holds. A composite that samples the view by `screen_uv` (relative to the drawing camera's own part of the screen) lines up. For an effect drawn through a view (Skybound's clouds, a planar mirror), make one view per camera and put each composite on a render layer only its own camera draws (each camera has its own **layers**).
- **A node parented to the camera** (`PARENT_CAMERA`, see `SPAWN3D`) moves with camera 0; the other cameras see it where camera 0 is. Shaders that place a quad from `dad_clip_from_world` (a full-screen pass quad) place it for whichever camera draws it.
- **The 2D layer** is one, over the whole screen: put each half's HUD in its own half (x < 0: the left camera's) and draw your own divider over the seam; the core's zone line (manifest `zones`) still shows between the players' zones.
- **Solo is full screen**: when one player plays, send `CAMERA3D`, never a half.
- An older core doesn't set `FLAG_SPLIT3D` and would skip the rest of a frame's commands at op 66, so keep the one shared camera there.

### Meshes, materials, textures and nodes

| # | Op | Payload | Semantics |
|---|---|---|---|
| 38 | `TEXTURE3D` | id u32, source u8, flags u8, then ASSET: name str, or RGBA8: w u32, h u32, bytes (u32 len + data) | A texture. The source is a package PNG/JPEG or raw RGBA8. Flags: `TEXF_SRGB` (colour, else linear data), `TEXF_REPEAT`, `TEXF_NEAREST`. Sending an id again replaces it. |
| 39 | `MESH3D` | id u32, flags u8, nverts u32, nidx u32, pos vec3·n, nrm vec3·n, [uv vec2·n], [uv1 vec2·n], [col vec4·n], [tangent vec4·n], idx u32·m | A triangle list. The optional streams are present when `MESHF_UV`, `MESHF_UV1`, `MESHF_COLOR` or `MESHF_TANGENT` is set. `MESHF_GEN_TANGENTS` has the engine make tangents from uv. **Vertex colours multiply the base colour** in standard materials. The `col` alpha is free for game shaders to use (wind weight, AO, kind). Sending an id again replaces the mesh wherever it is drawn (trails, ribbons). |
| 40 | `MATERIAL3D` | id u32, base col, emissive col (rgb HDR), roughness f32, metallic f32, reflectance f32, alpha u8, alpha_cutoff f32, flags u8, base_tex u32, normal_tex u32, emissive_tex u32 | A standard material: PBR, unlit (`MATF_UNLIT`) or emissive (bloom picks up emissive above 1). Alpha modes: `ALPHA_OPAQUE`, `MASK`, `BLEND`, `PREMULTIPLIED`, `ADD`, `MULTIPLY`. Flags: `MATF_DOUBLE_SIDED`, `MATF_NO_FOG`. Sending an id again changes it. |
| 41 | `MATERIAL_SHADER` | id u32, source u8, shader str, alpha u8, flags u8, nparams u8 (≤ 16), params vec4·n, tex u32 ×4 | A material drawn by **game WGSL** (see the contract below). The source is `SHADER_ASSET` (a package path) or `SHADER_INLINE` (the text itself). Flags: `MATF_DOUBLE_SIDED`, `MATF_NO_FOG`, `MATF_NO_DEPTH_WRITE`, `MATF_NO_DEPTH_TEST`, `MATF_VERTEX` (the WGSL defines `dad_vertex`). |
| 42 | `MATERIAL_PARAMS` | id u32, first u8, count u8, vec4·count | Updates shader params (per frame is fine). On a standard material, param 0 is the base colour and param 1 is the emissive. |
| 43 | `MATERIAL_TEXTURE` | id u32, slot u8 (0–3), tex u32 | Sets a texture slot of a shader material. |
| 44 | `SPAWN3D` | id u32, parent u32, mesh u32, material u32, pos vec3, rot quat, scale vec3, flags u8, layers u32 | A 3D node. mesh 0 means an empty group. parent 0 means the 3D root; `PARENT_CAMERA` (0xFFFFFFFF, SDK `scene3d::CAMERA`) means the main camera, so the node moves with it (full-screen composite quads, a headlight). Flags: `NODEF_VISIBLE`, `NODEF_CAST_SHADOW`, `NODEF_RECEIVE_SHADOW`, `NODEF_NO_CULL` (for meshes a vertex shader moves outside their bounds). **layers** is the render-layer bits; 0 means bit 0. |
| 45 | `TRANSFORM3D` | id u32, pos vec3, rot quat, scale vec3 | Moves a 3D node or light. |
| 46 | `SET_MESH3D` | id u32, mesh u32, material u32 | Swaps a node's mesh and/or material; 0 keeps the current one. |
| 47 | `INSTANCES3D` | id u32, parent u32, mesh u32, material u32, flags u8, layers u32, count u32, (pos, rot, scale)·count | One group node of `count` copies of a mesh, drawn as **one instanced draw**. Move, hide or despawn them all through the group. |
| 48 | `INSTANCES3D_SET` | id u32, first u32, count u32, (pos, rot, scale)·count | Moves some of the copies. A copy parked at zero scale (two axes or more) costs nothing: the engine hides it until it gets a size again. This doesn't apply to materials with their own `dad_vertex`, which may place vertices without the node's scale; those copies are still drawn. |

**Engine textures** can go anywhere a texture id goes:
- `TEX_WHITE` and `TEX_BLACK`;
- `TEX_NOISE`: 256² tiling value noise, one octave per channel (RGBA);
- `TEX_PLAYER_CARD + slot`: a player's live cut-out (RGB, alpha = matte).

**Views and paint targets are textures too.** Their ids work in any texture slot.

### Views (render to texture) and paint targets

| # | Op | Payload | Semantics |
|---|---|---|---|
| 50 | `VIEW3D` | id u32, mode u8, scale f32, w u32, h u32, flags u8, clear col, layers u32, plane_y f32, pos vec3, rot quat, fov_y_deg f32 | A **secondary camera into a texture**, drawn before the main view each frame. **scale** is relative to the main 3D target; 0 means use w × h. Modes: `VIEW_FOLLOW` (the main camera's pose and lens), `VIEW_MIRROR` (the main camera mirrored in y = plane_y: a planar reflection, sampled at `(screen_uv.x, 1 − screen_uv.y)`), `VIEW_FREE` (its own pos, rot and fov), `VIEW_OFF` (removes it). Flags: `VIEWF_HDR` (an Rgba16F target with linear values, else sRGB 8-bit) and `VIEWF_DEPTH` (a depth prepass that shader materials in this view read with `dad_scene_depth`); bits 4-5 (`VIEWF_CAMERA`) pick which main camera a following view follows (split screen, below). It draws only the nodes on its **layers**, with the scene's lights and fog. Send it again to change it. |
| 51 | `PAINT_TARGET` | id u32, w u32, h u32, clear col | A **persistent** RGBA8 (sRGB) texture that the engine never clears. |
| 52 | `PAINT_STAMPS` | target u32, count u32, (uv vec2, size vec2, angle f32, col, brush u32, seed u32, channel u8)·count | **Splat quads drawn into a paint target**, alpha-blended (colour alpha = opacity). Brushes: `BRUSH_DISC`, `BRUSH_SPLAT` (seeded lobes and droplets), `BRUSH_DRIP` (a run down v), or a game brush from 16 up. **channel** (0–7) is the coverage channel; `CHANNEL_NONE` doesn't count; `CHANNEL_ERASE` restores the clear colour. |
| 53 | `PAINT_BRUSH` | id u32 (≥ 16), asset str | A brush from a package PNG: its alpha is the mask, or its luminance if the PNG is opaque. |
| 54 | `PAINT_REGION` | target u32, region u32, rect vec4 (u0 v0 u1 v1) | Reports this region's coverage per channel in the input, 4 times a second. |
| 55 | `PAINT_CLEAR` | target u32, col | Refills the target (between rounds) and resets its coverage. |

**Cost model for paint:**
- Stamps are rasterised by the core and uploaded as dirty rectangles, so a stamp costs its own area and nothing per frame afterwards.
- Coverage comes from a channel map kept beside the colours.
- Nothing depends on the GPU keeping a render target alive, so it works the same on GLES.

### Players

| # | Op | Payload | Semantics |
|---|---|---|---|
| 56 | `AVATAR3D` | slot u8 (255 = all), on u8, style u8, view u8, alpha f32, rim f32, outline f32, variant u8, flags u8 | The engine's **3D avatar**: the **Cartoon** body. It is a stylised person about 5.5 heads tall, modelled in code: a T-shirt in the player's colour, trousers, sneakers, mitten hands, and a friendly live face (drawn by the shader: it blinks, glances about and shows a mood, `AVATAR3D_MOOD`). Skin and hair colours come from the camera; the build is masculine or feminine (masculine unless chosen, never inferred). It is baked once per player and style into a mesh of about 6–7k triangles in 1–2 ms, then **GPU-skinned** to 12 joints (10 bones and the two feet) posed every frame from the player's keypoints. The pose is fitted to the body's own bone lengths, so joints always meet, and the feet stay flat. The player's colour appears on the shirt, the Fresnel **rim** and the inverted-hull **outline** (metres; 0 = none; the face's details get none). **alpha** is the core's opacity (the rim stays solid), which gives the own-avatar-from-behind look. Styles: `AV3_PLAIN`, `AV3_EXPLORER` (hat, backpack), `AV3_FLYER` (wings along the arms), `AV3_BOXER` (gloves, headband), `AV3_PAINTER` (cap, paint bucket). Views: `AV3_BEHIND` (the body faces −Z, away from a camera on +Z) or `AV3_FRONT` (faces +Z, a mirror). **variant** sets the hairstyle; 255 picks it from the player. Flags: `AV3F_SHADOW`, `AV3F_CONTACT`, `AV3F_SIT` (**seated**, a sled or a kart: `AVATAR3D_PLACE`'s point is the seat under the hips, the legs lie forward whatever the player's do, the upper body stays tracked so a body turn shows; leave `AV3F_CONTACT` off), `AV3F_SIT_HOLD` (with `AV3F_SIT`: the hands hold the seat's sides, about 0.6 m apart), and the **finish** in the high four bits, which matches the game's art: `AV3F_REALISTIC` (lit, a faint rim), `AV3F_COMIC` (cel bands, halftone, black ink), `AV3F_LOWPOLY` (real facets), `AV3F_STARLIGHT` (see-through glow), `AV3F_NEON` (dark body, neon edge), `AV3F_BLOCKY` (squared parts). Children are a little smaller. It is **smoothed**: bone directions are critically damped and foreshortening depth is filtered, so it never jitters. |
| 57 | `AVATAR3D_PLACE` | slot u8, pos vec3, rot quat, scale f32, follow f32 | Per-player world placement, used by avatars and cards. **pos** is between the feet on the ground. **rot** turns the whole figure (pitch it −90° for prone flight). **scale** is relative to the player's own size. **follow** is how many metres the figure moves sideways as the player crosses the camera's whole view; 0 pins it. |
| 58 | `ATTACH3D` | node u32, slot u8 (255 = detach), joint u8, offset vec3, flags u8 | A 3D node follows a player's joint (`JOINT_HEAD`, `CHEST`, `HIPS`, shoulders, elbows, wrists, knees, ankles), with an offset in the joint's frame. `ATTACHF_ROTATE` makes it turn with the bone. `ATTACHF_HAND` on a wrist follows the **hand's centre** instead (the palm: the wrist moved on along the forearm by `HAND_OF_FOREARM`, 0.3 of it), the offset added in world space: something held (`ctx.attach3d_hand`; `ctx.avatar_hand` reads where it was drawn). Works for avatars and cards alike: gloves, a balloon, glowing fists, a snowball. |
| 59 | `PLAYER_CARD` | slot u8 (255 = all), mode u8, height f32, outline f32, shadow f32, rim f32, paint u32 | The player's **relit camera cut-out**, stood at the placement and turned to the camera. It is relit to the scene: matte normals, wrap diffuse from the key light, sky/ground fill, a rim light where the key is behind them, light wrap, de-lighting gain, a sun-projected contact-hardening shadow and a contact pool. It is depth-tested, so scene objects pass in front of and behind it. Modes: `CARD_OFF`, `CARD_CUTOUT`, `CARD_SILHOUETTE`. **outline** is in px, in the player's colour (it also hides matte noise). **paint** is a paint target laid over the card, inside the matte. **height** in metres; 0 means from the player. |
| 60 | `PLAYER_CARD_LIGHT` | from_sun u8, key_dir vec3, key col, sky col, ground col, wrap f32 | How cards are relit. With **from_sun**, the light comes from the scene's first sun and its ambient light. |
| 67 | `AVATAR3D_POSE` | slot u8 (255 = all), on u8, then if on: 15 × vec3 | A **game-given pose** for an avatar, instead of the player's own: stills, demos, attract screens (SDK `Ctx::avatar3d_pose`, named poses in `dadtainment_sdk::poses`). The keypoints are body metres in `poses::KEYPOINTS` order: nose, ears, shoulders, elbows, wrists, hips, knees, ankles, each pair left then right, left on screen left. Y is up, and z points toward where the figure faces. The core keeps the lower foot on the floor, and draws the avatar even with nobody in the seat. **on** 0 goes back to the player. Check `FLAG_AVATAR_POSE` first. |
| 68 | `AVATAR3D_MOOD` | slot u8 (255 = all), mood u8, blend f32 | The **mood the avatar's face shows** (the Cartoon body's live face), blended in over **blend** seconds (0–10; 0 is at once). SDK: `ctx.avatar_mood(slot, Mood::Joy, 0.3)`, `ctx.avatar_mood_all(..)`. Moods: `MOOD_AUTO` (0, the default), `MOOD_CALM` (relaxed lids, a soft smile), `MOOD_HAPPY` (the gentle smile), `MOOD_JOY` (an open-mouth grin, raised brows, eyes squeezed into happy arcs), `MOOD_FOCUS` (determined: brows down, flat upper lids, a set mouth), `MOOD_SURPRISE` (wide eyes, brows up, a round open mouth) and `MOOD_EFFORT` (strain for climbing or pushing: eyes squeezed shut, gritted teeth). An unknown value is auto. **Auto** reads the mood from the body: arms up or a jump is joy (it lingers a second), a sustained fast move is effort, standing still for two seconds is calm, and otherwise it is the gentle smile. A game's mood holds until the game sends another (`Mood::Auto` hands it back to the body) or the game ends. Whatever the mood, the face keeps its own life: blinks every 2–6 s (now and then a double blink) and small eye darts. Games that never send it (every game before it) get auto. Check `FLAG_AVATAR_MOOD` first; the SDK call does, and skips it on an older core. |

**Pinned limbs and the body's shape** (ops 90–91, after protocol 1; check `FLAG_AVATAR_LIMBS`, SDK `Ctx::avatar_limb` / `avatar_body`):

| # | Op | Payload | Semantics |
|---|---|---|---|
| 90 | `AVATAR3D_LIMB` | slot u8, limb u8 (`LIMB_*`), weight f32, target vec3, normal vec3, grip u8 (`GRIP_OPEN`, `GRIP_HOLD`, `GRIP_PINCH`), blend f32 | Pins a hand (palm centre) or foot (toe) to a world point, or lets it go (weight 0). The engine solves the limb with a two-bone reach whose elbow bends down and out, away from the surface (knee out and a little forward). The shoulder rises and comes forward on a long reach. The hand turns its palm to the surface (`normal`) and curls round a hold. A new target is reached in an arc: lift off along the normal, travel, place, over `blend` seconds. Weight below 1 blends with the player's own pose. |
| 91 | `AVATAR3D_BODY` | slot u8, lean f32, hips vec3, shift f32, blend f32 | The upper body bent forward at the hips (radians, toward where the figure faces); the hips moved (metres, in the figure's frame: x right on screen, y up, z toward its front); with `shift`, the hips follow the pinned foot that moved last. Blended over `blend` seconds. |

The Cartoon body has four more joints for this: hands at the wrists and fingers at the knuckles (the mitten's front half curls). The solve is analytic, a few dozen vector operations per avatar per frame (`src/scene3d/avatar2/limbs.rs`, with its tests). Peak Pursuit (climb) is the first game to use it.

**The body** (engine side; no op): an `AVATAR3D` body takes the player's
skin and hair colours from the camera (locked a few seconds after
joining) and the style's own outfit. Its build is masculine unless
something chooses otherwise (`avatar3d::chosen_body`, a hook with no UI;
never inferred from the camera). The avatar studio's personalities and
likeness scan were removed on 2026-11-16.

**Who's who and saves** (ops 62–65, not part of the 3D tier but often used
with it): a seat's guessed and confirmed family profile, quick new
profiles, and small per-profile saves for each game. docs/SDK-PROFILES.md.

### Heat

- **Render scale 0** (the default) is managed by the engine. While the phone's ThermalGuard is at level 1 (warm), the 3D resolution steps down from 0.667 to 0.55. If it is still warm after 60 s, it steps down again to 0.5. It steps back up one step only after 45 s at level 0, so it doesn't flicker. The UI stays native throughout.
- **An explicit `render_scale`** is left alone. The game handles heat itself (its own quality tiers).
- **What games can read:**
  - `ctx.thermal_level()`: 0 normal, 1 warm (ease effects off), 2 paused to cool down.
  - `ctx.avatar_detail()`: 5..1, which the core lowers with heat.
  - Both were in the input before the 3D tier.
  - `ctx.frame_load()`: the share of recent frames that **missed the core's pacing deadline**, smoothed over about 1 s. **Use this, not fps**, to decide when a game is too heavy: the phone paces frames to its camera (~30 fps) however light the frame.
    - A frame misses when it starts more than 1.5× the pace after the previous one. The pace is 1/30 s on the phone and 1/60 s on a desktop, so a miss means a camera frame was skipped.
    - Scale: 0 means every frame is on time, 0.5 means every other frame is late, and 1 means none keeps up.
    - It counts CPU and GPU overload alike, since either delays the next frame. Waiting for the camera, vsync or the swapchain never counts.
    - Gaps over 0.5 s (a pause) aren't counted. An older core gives 0 (no signal).
    - The first version measured busy time, and on the phone it read ~1.0 at a steady 30 fps, because the camera-paced waits were counted as work.
    - The core logs it every 10 s on the `rendered … frames/s, frame load …` line.
    - Splat Squad, Neon Knockout and Skybound step their quality down when it averages above 0.5 for 3 s.

### Input additions (appended after `avatar_detail`)

| Field | Wire | Meaning |
|---|---|---|
| `FLAG_3D` (1024) | flags | The core has this tier. |
| `FLAG_SPLIT3D` (8192) | flags | The core has split screen (`CAMERA3D_VIEW`, `ctx.split3d_available()`). |
| `paint` | u32 n, (target u32, region u32, f32 ×8)·n | Each `PAINT_REGION`'s coverage per channel (0–1). |
| `material_errors` | u32 n, u32·n | Shader materials whose WGSL failed, each reported once. They are drawn with the default material. |
| `frame_load` | f32 (after `avatar3d`) | The share of frames missing the pacing deadline (see Heat). |
| `avatar3d` | per slot: u8 present, then 13 × vec3 | Where each player's avatar or card joints were drawn last frame, in world metres (`JOINT_*` order). Use it for 3D hit tests. |

## WGSL material contract

A shader material's WGSL is **game code wrapped by the engine**. The engine owns the bindings, the vertex and fragment entry points, skinning-free mesh transforms, lighting, fog and the pipeline state. The game writes plain WGSL **functions**. Because the binding layout is fixed by the engine, a game shader cannot mismatch it.

### The game defines

```wgsl
// Required: the colour of a fragment (alpha per the material's alpha mode;
// premultiplied for ALPHA_PREMULTIPLIED). Fog is applied after it unless
// the material has MATF_NO_FOG.
fn dad_fragment(f: DadFragment) -> vec4<f32>

// Only with MATF_VERTEX: move the vertex (wind, particles, shards).
// Start from dad_vertex_default(v) and change what you need.
fn dad_vertex(v: DadVertex) -> DadVertexOut
```

The game may also define any helper functions, consts and structs. Names starting with `dad_` or `Dad` are reserved.

### The engine provides

```wgsl
struct DadVertex {
    position: vec3<f32>,        // local space
    normal: vec3<f32>,          // local space
    uv: vec2<f32>,              // (0,0) if the mesh has none
    uv1: vec2<f32>,
    color: vec4<f32>,           // (1,1,1,1) if none
    instance_origin: vec3<f32>, // this node's / instance's world position (a per-instance seed)
    vertex_index: u32,
};
struct DadVertexOut {
    world_position: vec3<f32>,
    world_normal: vec3<f32>,
    uv: vec2<f32>,
    uv1: vec2<f32>,
    color: vec4<f32>,
};
struct DadFragment {
    world_position: vec3<f32>,
    world_normal: vec3<f32>,    // unit; flipped to face the camera on back faces
    uv: vec2<f32>,
    uv1: vec2<f32>,
    color: vec4<f32>,
    frag_coord: vec4<f32>,      // pixel in the target, depth in z
    screen_uv: vec2<f32>,       // 0..1 across the view (v down)
    view_dir: vec3<f32>,        // unit, surface -> camera
    front_facing: bool,
};
struct DadSurface {             // input to dad_lit
    base_color: vec4<f32>,
    emissive: vec3<f32>,
    roughness: f32,
    metallic: f32,
    reflectance: f32,
    normal: vec3<f32>,          // world space, unit
    occlusion: f32,
};

fn dad_param(i: u32) -> vec4<f32>            // MATERIAL_PARAMS (16 vec4)
fn dad_time() -> f32                         // the game's clock (ctx.time()), wraps hourly
fn dad_tex0(uv: vec2<f32>) -> vec4<f32>      // .. dad_tex3: slot textures, sampled
fn dad_tex0_lod(uv: vec2<f32>, lod: f32) -> vec4<f32>  // .. dad_tex3_lod (usable in dad_vertex)
fn dad_tex0_size() -> vec2<f32>              // .. dad_tex3_size, in texels
fn dad_vertex_default(v: DadVertex) -> DadVertexOut     // the usual local -> world
fn dad_surface(f: DadFragment) -> DadSurface            // defaults: white, rough 0.6, f.world_normal
fn dad_lit(s: DadSurface, f: DadFragment) -> vec4<f32>  // Bevy PBR: suns + shadows, point/spot, ambient
fn dad_fog(c: vec4<f32>, world_position: vec3<f32>) -> vec4<f32>  // the scene's fog (applied for you)
fn dad_camera_position() -> vec3<f32>
fn dad_view_size() -> vec2<f32>              // the target's size in pixels
fn dad_clip_from_world() -> mat4x4<f32>
fn dad_world_to_screen_uv(p: vec3<f32>) -> vec2<f32>
fn dad_scene_depth(frag_coord: vec4<f32>) -> f32   // the view's depth prepass (reverse-Z NDC, 0 = far); 0 without VIEWF_DEPTH
fn dad_view_distance(ndc_depth: f32) -> f32        // reverse-Z NDC depth -> metres along the view axis
fn dad_sun_direction() -> vec3<f32>          // towards the first sun (unit)
fn dad_sun_color() -> vec3<f32>              // its colour x illuminance x exposure (what dad_lit uses)
fn dad_ambient() -> vec3<f32>
fn dad_hash13(p: vec3<f32>) -> f32           // 0..1
fn dad_noise3(p: vec3<f32>) -> f32           // smooth value noise 0..1
```

### Bindings

These are fixed and engine-owned; the game never declares them. All are in material group 2:
- **binding 0:** a uniform of `params: array<vec4<f32>, 16>` plus an engine `misc` vec4 (the time offset).
- **bindings 1–8:** four texture/sampler pairs (slots 0–3). Unset slots are white.
- The view (camera, exposure, fog), the lights and shadows, and the globals (time) come from Bevy's mesh view bindings.

### What the engine does with it

- It wraps the game's text with the provided structs and functions plus its own `@vertex` and `@fragment` entry points. Each material gets one shader module.
- **The check before the GPU.** The game's text is parsed and validated with naga against a stub of this exact API before it reaches the GPU.
  - If that fails, the engine logs the error with line numbers, reports the material in `material_errors`, and draws the node with a plain default material (light grey PBR).
  - The app never crashes on a bad shader.
  - A shader that passes the check but fails the GPU pipeline anyway is logged by Bevy and simply not drawn.
- **Shadows and the depth prepass** use the undisplaced mesh. A material that moves vertices far (particles, shards) should be spawned without `NODEF_CAST_SHADOW`.
- The parameter and texture updates are plain uniform and binding updates. Changing params every frame costs one small upload per material.

### Example: foliage wind

```wgsl
fn dad_vertex(v: DadVertex) -> DadVertexOut {
    var o = dad_vertex_default(v);
    let w = v.color.a;                                  // wind weight baked in vertex alpha
    let p = dad_param(0);                               // x amplitude, y speed, z gust
    let ph = dot(v.instance_origin.xz, vec2(0.37, 0.71));
    o.world_position += vec3(sin(dad_time() * p.y + ph), 0.0, cos(dad_time() * p.y * 0.8 + ph)) * p.x * w;
    return o;
}
fn dad_fragment(f: DadFragment) -> vec4<f32> {
    var s = dad_surface(f);
    s.base_color = vec4(f.color.rgb * dad_tex0(f.uv).rgb, 1.0);
    return dad_lit(s, f);
}
```

### Recipes for the four games

| Need | How |
|---|---|
| Splat Squad paint atlases | `PAINT_TARGET` per atlas, with `PAINT_STAMPS` for splats, drips (`BRUSH_DRIP`) and the wave swath (a row of stamps). The town material samples the atlas through `uv1` (the game auto-projects UV1 per surface). Coverage comes from `PAINT_REGION` and `ctx.paint_coverage`. |
| Splat Squad squad photo | `PLAYER_CARD` with `paint` set to a small paint target, and celebration stamps on it. |
| Neon reflection | `VIEW3D { mode: VIEW_MIRROR, plane_y: floor, scale: 0.5, layers: GLOW }`. The glow objects are on layers `1 | GLOW`. The floor's shader samples the view at `(screen_uv.x, 1 − screen_uv.y)` with its own distortion. |
| Neon shards and particles | One static mesh of quads with seeds in `uv1` and colours, plus a `dad_vertex` that animates by `dad_time() − dad_param(0).x` (burst start). Spawn with `NODEF_NO_CULL`, not casting shadows. |
| Skybound clouds | `VIEW3D { mode: VIEW_FOLLOW, scale: 0.25–0.375, flags: VIEWF_HDR \| VIEWF_DEPTH, layers: CLOUDS \| OCCLUDERS }`. A cloud box (or a camera-facing quad) carries the raymarch WGSL on the `CLOUDS` layer and stops at `dad_scene_depth`. Island proxies are on `OCCLUDERS`. The main scene composites the result with a full-screen quad parented to the camera (parent `CAMERA`, at z = −0.5; `ALPHA_PREMULTIPLIED`, `MATF_NO_DEPTH_TEST`) that samples the view texture by `screen_uv`. The engine test's `clouds` scene does exactly this. The game passes the camera's forward in a param, so the march can stop at `dad_view_distance(depth) / dot(ray, forward)`. Temporal reprojection uses a second view texture and the game's own params (last frame's `clip_from_world` in four params). |
| Lost Temple foliage, shafts, waterfall | Shader materials with `MATF_VERTEX` for wind (above). Shafts and mist are `ALPHA_ADD` with `MATF_NO_DEPTH_WRITE`. HLOD comes from game-side swaps (`SET_MESH3D` by distance) or two nodes. |
| Every game | `AVATAR3D` plus `AVATAR3D_PLACE` per seated slot, and `ATTACH3D` for held things. `PLAYER_CARD` for the end-of-round "celebrate together" photo. |

## Status

| Part | State |
|---|---|
| Ops 32–60, SDK, input additions | Implemented in the SDK, with tests. |
| Engine side | Implemented in src/scene3d/. The engine test `game-modules/test3d` drives every op (`DAD_GAME=test3d DAD_GAME_ARGS=scene=world|styles|cards|clouds|fallback`). |
| `SET_MESH3D` on an instance group | Does nothing (the group node has no mesh). Hide or show a whole group with `VISIBLE`; to swap meshes, keep two groups. |
| Derivatives in game WGSL | `dpdx`/`dpdy` and `textureSample` are fine in `dad_fragment`, in uniform control flow (the naga check enforces it). |
| Camera cut-outs on the phone | **Wired but untested: needs the phone test.** Snapdragon only: the selfie segmenter (Apache-2.0) runs on ONNX/QNN at up to 8 Hz with a smoothed matte (src/pose/rustpipe/segment.rs). Tensor and generic flavors have no cut-outs yet. The desktop feeds cards from offline mattes of recorded frames (`DAD_CUTOUTS`; family imagery, which stays on this PC). |
