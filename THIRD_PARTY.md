# Third-party components

Everything in this repository that was not written for DadTainment, and
everything the build pulls in. "Redistribute" says whether the component
may be shipped in this source tree and in an APK built from it.

Original code, art, sound effects, music and card images made for this
project are under Apache-2.0 (`LICENSE`) and are not listed here.

## 1. In the source tree

### Pose and segmentation models

| Path | Source | Licence | Redistribute |
|---|---|---|---|
| `app/src/qnn/assets/pose_detector_w8a16.onnx`, `pose_landmarks_w8a16.onnx` | MediaPipe Pose Landmarker (BlazePose GHUM 3D, `pose_landmarker_full.task` from `storage.googleapis.com/mediapipe-models`), converted, pruned and quantized by `tools/npu/build_models.sh` | Apache-2.0 (Google) | Yes |
| `app/src/qnn/assets/movenet_multipose_512x288.onnx` | MoveNet MultiPose Lightning float16 TFLite (Kaggle `google/movenet`, formerly TF Hub), converted and quantized by `tools/npu/movenet/build_movenet.sh` | Apache-2.0 (Google) | Yes |
| `app/src/litert/assets/movenet_heads_512x288.tflite` | MoveNet MultiPose Lightning, re-headed for LiteRT (`tools/npu/movenet/build_movenet.sh` step 8, `onnx-edit litert-model`) | Apache-2.0 (Google) | Yes |
| `app/src/tensor/assets/movenet_heads_512x288.npu.tensor_g4.tflite`, `app/src/tensor/assets/edgetpu/movenet_heads_512x288_tensor_g4.bin` | The LiteRT MoveNet model compiled for the Tensor G4 TPU on a phone (`tools/litert-npu-probe/compile_on_device.sh`, `tools/edgetpu/compile.sh`) | Apache-2.0 (model); compiled output of Google's on-device compiler | Yes |
| `app/src/universal/assets/movenet_heads_512x288.hexagon.tflite`, `tools/litert-int8/movenet_heads_512x288.a8w8.tflite` | MoveNet MultiPose Lightning, 8-bit quantized with Google's AI Edge Quantizer (the hexagon model: its static int8 recipe, which `tools/hexagon/build_model.sh` now rebuilds byte for byte in Rust; the a8w8 model: `tools/litert-int8`) | Apache-2.0 (Google) | Yes |

The quantized models were calibrated on camera frames that are not part of
this repository.

### Fonts

| Path | Source | Licence | Redistribute |
|---|---|---|---|
| `assets/LilitaOne-Regular.ttf` | Lilita One (Google Fonts) | SIL OFL 1.1, Reserved Font Name "Lilita" (`assets/LilitaOne-OFL.txt`) | Yes, with the licence file |
| `assets/PopcornOutline-04.ttf`, `-06.ttf`, `-10.ttf` | Outline versions of Lilita One made by `tools/fonts` (first built with the earlier Python tool, fontTools + skia-pathops), renamed as the OFL requires | SIL OFL 1.1 | Yes, with the licence file |
| `assets/ArchivoBlack-Regular.ttf` | Archivo Black (Omnibus-Type) | SIL OFL 1.1 (`assets/ArchivoBlack-OFL.txt`) | Yes, with the licence file |
| (compiled in) Fira Mono subset | Bevy's `default_font` feature | SIL OFL 1.1 | Yes |

### 3D avatar assets

| Path | Source | Licence | Redistribute |
|---|---|---|---|
| `bundled/avatar/*.dxav`, `body_*.png`, `hair_*.png` | Quaternius "Universal Base Characters" (free version, quaternius.com), packed by `tools/avatar-pack` | CC0 1.0 (`bundled/avatar/LICENSE-Quaternius-CC0.txt`) | Yes |

`tools/avatar-pack` expects the original glTF files, which are not
in this repository; download the kit from quaternius.com to rebuild.

### Sounds, music and voice

| Path | Source | Licence | Redistribute |
|---|---|---|---|
| `assets/*.wav` (game sounds, `music.wav`) | Synthesised from code by `tools/sfx` (`sfx sounds`; no samples) | Apache-2.0 (this project) | Yes |
| `assets/home.wav` | Synthesised by `tools/sfx` (`sfx home`; no samples) | Apache-2.0 (this project) | Yes |
| `tools/sfx/src/ziggurat.rs` | Ziggurat tables for normal random numbers, from NumPy (`numpy/random/src/distributions/ziggurat_constants.h`) | BSD-3-Clause (NumPy) | Yes (with the NumPy notice) |
| `assets/say-*.ogg` | The engine's spoken prompts (`tools/tts/engine-lines.txt`), rendered by `tools/tts` (Rust) with the Kokoro-82M voice model (hexgrad, Apache-2.0 weights; voices `af_heart`, `af_bella`; the int8 ONNX export from kokoro-onnx, MIT) through ONNX Runtime (MIT) and misaki's English G2P (Apache-2.0 lexicons; the misaki-rs port, MIT, with spaCy's `en_core_web_sm` tagger, MIT), with no espeak (GPL) fallback. The first clips came from the same model and G2P through the earlier Python tool (kokoro-onnx, misaki) | Generated output; Apache-2.0 (this project) | Yes |

### Images and icons

| Path | Source | Licence | Redistribute |
|---|---|---|---|
| `docs/images/*.png` | Screenshots of the engine | Apache-2.0 (this project) | Yes |
| `assets/android-res/**`, `tools/dadtainment.ico`, `tools/branding/*.svg`, `docs/images/*.svg` | Rendered from the project logo by `tools/branding/make_icons.sh` (headless Chrome or Edge, then `tools/branding/icon-pack`, a Rust tool in its own Cargo workspace using the `image` crate 0.25, MIT OR Apache-2.0; developer machines only, not redistributed) | Apache-2.0 (this project) | Yes |

### Build scaffolding

| Path | Source | Licence | Redistribute |
|---|---|---|---|
| Build scripts (`game.env`, `setup_env.sh`, `increment_version.sh`, parts of `buildanddeploy.sh`), Gradle wrapper scripts | GameBase (github.com/maxfridbe/GameBase) | Apache-2.0 | Yes (credited in `NOTICE`) |
| `gradle/wrapper/gradle-wrapper.jar` | Gradle 8.6 wrapper | Apache-2.0 | Yes |
| `bundled/games/popcorn.dadgame` | Built from `game-modules/popcorn` by `tools/dadgame` | Apache-2.0 (this project) | Yes |

## 2. Fetched at build time (not in the source tree)

### Rust crates

`Cargo.lock` pins 540 packages: 534 from crates.io and 6 in this
workspace. Licences, as declared in each crate's own `Cargo.toml`:

| Licence expression | Crates |
|---|---|
| MIT OR Apache-2.0 (incl. "MIT/Apache-2.0", "Apache-2.0 OR MIT") | 349 |
| MIT | 74 |
| Apache-2.0 WITH LLVM-exception (wasmtime, cranelift), alone or OR Apache-2.0 OR MIT | 37 |
| Apache-2.0 | 17 |
| Zlib, or Zlib OR MIT OR Apache-2.0 | 19 |
| Unlicense OR MIT | 8 |
| BSD-3-Clause (bindgen, ogg, pp-rs) | 4 |
| BSD-2/3-Clause OR MIT OR Apache-2.0, or BSD-3-Clause OR Apache-2.0 (yuv, moxcms, pxfm) | 9 |
| MIT-0 (encase) | 3 |
| ISC (libloading) | 2 |
| CC0-1.0 (hexf-parse, tiny-keccak), or CC0-1.0 OR ... | 4 |
| 0BSD OR MIT OR Apache-2.0 (adler2) | 1 |
| (MIT OR Apache-2.0) AND Unicode-3.0 (unicode-ident) | 1 |
| (MIT OR Apache-2.0) AND IJG (jpeg-encoder) | 1 |
| Zlib AND (MIT OR Apache-2.0) (bevy_mikktspace) | 1 |
| Apache-2.0 AND MIT (dpi) | 1 |
| MIT OR Apache-2.0 OR LGPL-2.1-or-later (r-efi; used under MIT/Apache) | 2 |
| Apache-2.0 OR GPL-2.0-only (self_cell; used under Apache-2.0) | 1 |

All are permissive or offer a permissive choice; no copyleft obligation
applies. Crates of note:

| Crate | Version | Licence | Role |
|---|---|---|---|
| bevy | 0.15.3 | MIT OR Apache-2.0 | Engine, rendering, audio, windowing |
| wgpu / naga | 23 | MIT OR Apache-2.0 | GPU API, WGSL validation of game materials |
| wasmtime, cranelift | 50 / 0.137 | Apache-2.0 WITH LLVM-exception | Runs the game modules |
| ort | 2.0.0-rc.15 | MIT OR Apache-2.0 | ONNX Runtime bindings (loaded dynamically) |
| cpal, oboe, oboe-sys | 0.15 / 0.6 | Apache-2.0 | Audio output; oboe-sys compiles Google's Oboe C++ library into the APK |
| jni, ndk-sys | 0.21 / 0.6 | MIT OR Apache-2.0 | Android framework and NDK access |
| yuv | 0.8.19 | BSD-3-Clause OR Apache-2.0 | Camera frame conversion |
| zune-jpeg, jpeg-encoder | 0.4 / 0.6 | MIT OR Apache-2.0 OR Zlib; (MIT OR Apache-2.0) AND IJG | Recording and replay |
| zip | 2 | MIT | Game packages |
| lewton | 0.10 | MIT OR Apache-2.0 | Ogg Vorbis decoding (music import) |
| bevy_embedded_assets | 0.12 | MIT OR Apache-2.0 | Embeds `assets/` in the binary |
| windows | 0.58 | MIT OR Apache-2.0 | Windows webcam and DirectML |

The summary was produced from the crates' published metadata for the
versions in `Cargo.lock`; regenerate it when the lock file changes (for
example with `cargo about` or `cargo deny check licenses`).

### Android libraries (Gradle, `gradle/libs.versions.toml`)

Only the arm64 `.so` files of these packages are put into the APK; none of
their Java code.

| Package | Version | Flavours | Licence | Redistribute in an APK |
|---|---|---|---|---|
| `com.microsoft.onnxruntime:onnxruntime-android-qnn` | 1.29.0 | snapdragon, universal | MIT | Yes |
| `com.qualcomm.qti:qnn-runtime` (dependency of the above) | 2.42.0 as resolved | snapdragon, universal | Qualcomm "AI Stack License" (proprietary; `LICENSE.pdf` and `NOTICE.txt` inside the package) | Yes, as object code inside an application only (section 1(iv)), never on its own; keep Qualcomm's notices. Not part of this repository |
| `com.google.ai.edge.litert:litert`, `litert-gpu` | 1.4.2 | tensor, generic, universal | Apache-2.0 | Yes |
| `com.google.ai.edge.litert:litert` (LiteRT 2 runtime), `litert-npu-runtime-google-tensor` | 2.3.0 | tensor, universal | Apache-2.0 | Yes |
| `org.tensorflow:tensorflow-lite-hexagon` | 2.16.1 | universal | Apache-2.0 | Yes |
| Android Gradle Plugin | 8.4.0 | build only | Apache-2.0 | Not redistributed |
| `libc++_shared.so` from the Android NDK 26.1 | | all | Apache-2.0 WITH LLVM-exception | Yes |

### Qualcomm libraries: not in this repository

- **QNN runtime**: arrives through Maven with
  `onnxruntime-android-qnn` when you build the snapdragon or universal
  flavour (see above). Nothing to download by hand. Its licence is
  Qualcomm's AI Stack License (`LICENSE.pdf` in the package): it allows
  distributing the libraries in object code as part of your application,
  not on their own, with Qualcomm's notices (`NOTICE.txt`) kept. Read it
  before distributing an APK; it also lists prohibited uses, an
  indemnity, export rules, and lets Qualcomm end the licence at any time.
- **`libhexagon_nn_skel_v66.so`** (optional, Snapdragon 855/865 DSP route
  in the universal flavour): from Google's `hexagon_nn_skel_v1.20.0.1.run`,
  under Qualcomm's click-through PKLA. If you accept it, copy the library to
  `app/src/hexagon-local/jniLibs/arm64-v8a/` (ignored by git); without it
  the universal build uses the GPU on those phones. Distributing an APK
  with it requires an end-user agreement as the PKLA describes.

### Windows laptop play (fetched at run time, not redistributed)

`tools/fetch_onnxruntime.ps1` downloads, verifies and unpacks into
`target/onnxruntime-dml`:

| Package (nuget.org) | Version | Licence |
|---|---|---|
| Microsoft.ML.OnnxRuntime.DirectML (`onnxruntime.dll`) | 1.24.4 | MIT |
| Microsoft.AI.DirectML (`DirectML.dll`) | 1.15.4 | Microsoft DirectML licence (redistributable) |

The laptop's float pose models (`tools/pose_onnx`, not in git) are built
from the same Apache-2.0 MediaPipe and MoveNet models by `tools/npu`.

### Voice pre-render tool (`tools/tts`, developer machines only, not redistributed)

A Rust tool in its own Cargo workspace (`tools/tts/Cargo.lock`), not part
of the engine build. It loads the same `onnxruntime.dll` as laptop play.

| Item | Version | Source | Licence |
|---|---|---|---|
| `kokoro-v1.0.int8.onnx` (Kokoro-82M, int8 ONNX export) | model-files-v1.0, SHA-256 `6e742170…cb` | https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0 | Apache-2.0 (hexgrad's weights); export by kokoro-onnx, MIT |
| `voices-v1.0.bin` (Kokoro voice styles) | model-files-v1.0, SHA-256 `bca610b8…7d` | same release | Apache-2.0 |
| `config.json` (Kokoro phoneme vocabulary) | SHA-256 `5abb01e2…7f` | https://huggingface.co/hexgrad/Kokoro-82M | Apache-2.0 |
| misaki-rs (Rust port of misaki's English G2P; embeds misaki's lexicons and spaCy's `en_core_web_sm` tagger weights) | 0.11.0, no default features (no espeak-ng) | crates.io | MIT (code); lexicons Apache-2.0 (misaki); tagger MIT (spaCy) |
| ort | 2.0.0-rc.15 | crates.io | MIT OR Apache-2.0 |
| vorbis-enc (aoTuV, the tuned libvorbis encoder, ported to pure Rust) | 0.1.1 | crates.io | BSD-3-Clause |
| lewton, zip, serde_json | 0.10 / 2 / 1 | crates.io | MIT OR Apache-2.0; MIT; MIT OR Apache-2.0 |

The model files stay in `tools/tts/model/` (ignored by git).

### Model-build tools in Rust: code they follow (developer machines only, not redistributed)

These tools are this project's own code (Apache-2.0). Parts of them are
translations of, or follow the layout of, other projects' code:

| Tool | Follows | Licence |
|---|---|---|
| `tools/tflite-io` | TensorFlow Lite's model schema (`schema.fbs`; the option and operator tables are generated from it), the FlatBuffers Python builder's file layout, and TensorFlow Lite's sparse-to-dense `FormatConverter` | Apache-2.0 (TensorFlow, FlatBuffers) |
| `tools/onnx-quant` | ONNX Runtime's Python quantisation tools (`onnxruntime/python/tools/quantization`): QNN pre-processing, min-max calibration, QDQ insertion and naming | MIT (Microsoft) |
| `tools/onnx-edit from-tflite` | tf2onnx's TFLite handlers (op mapping and graph layout) | Apache-2.0 (ONNX project) |
| `tools/onnx-edit litert-model` (`to_tflite.rs`) | onnx2tf 1.29.10: its op mapping for this graph's ops (`ops/Conv.py`, `Clip.py`, `Sub.py`, `Mul.py`, `Resize.py`, `AveragePool.py`, `Cast.py`, `Slice.py`), its Keras layer naming and probe ops; onnx-graphsurgeon's topological order | MIT (onnx2tf); Apache-2.0 (onnx-graphsurgeon, NVIDIA) |
| `tools/onnx-edit litert-model` (`to_tflite.rs`) | TensorFlow 2.21's TFLite converter: op lowering and bias/activation fusion, import order (`GetReversePostOrder`), name uniquing, the op-version table behind `min_runtime_version`, the CONVERSION_METADATA record | Apache-2.0 (TensorFlow) |
| `tools/tflite-io` `equalize`, `hexagon-quantize` (`hexagon.rs`, `quantize.rs`) | AI Edge Quantizer 0.10.1 (`ai_edge_quantizer`): the `static_wi8_ai8` recipe's min/max uniform quantization, parameter generation and transformation instructions (tensor duplication, QUANTIZE insertion); ai-edge-litert's `flatbuffer_utils` model reading (buffer compaction) | Apache-2.0 (Google) |
| `tools/tflite-io` (`litert.rs`) | LiteRT's C API headers (`c_api.h`, the XNNPACK delegate's options) for loading `libLiteRt` at run time | Apache-2.0 (Google) |
| `tools/pose-eval` | libjpeg-turbo's JPEG codec, OpenCV's resize and warpAffine maths, numpy's float32 `exp`, pairwise sums and `default_rng` choice, reimplemented for byte-identical results | BSD-3-Clause / IJG (libjpeg-turbo), Apache-2.0 (OpenCV), BSD-3-Clause (numpy) |

### LiteRT library for the hexagon model build (fetched, not redistributed)

`tools/hexagon/fetch_litert.sh` downloads `libLiteRt` (Windows, Linux or
macOS) from Google's ai-edge-litert 2.3.0 wheel on PyPI (Apache-2.0,
SHA-256 pinned) into `target/litert`; `tools/tflite-io` loads it to run
the float model during the hexagon model build.

## 3. Not included

The players' camera cut-outs (`src/pose/rustpipe/segment.rs`, off unless
started with `--ez cutouts true`) need a person-segmentation model,
`app/src/qnn/assets/mediapipe_selfie.onnx` with its weights
`mediapipe_selfie.data`, which this repository does not include. Without
it the feature logs "no segmenter" and the cut-out cards stay empty.
