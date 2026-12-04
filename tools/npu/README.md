# NPU pose models

The app runs pose estimation on the phone's Hexagon NPU. For one player it
uses MediaPipe's own BlazePose models (`pose_landmarker_full`; see
`src/pose/rustpipe/blaze.rs`), converted so the Snapdragon 888's v68 NPU can run them
through ONNX Runtime's QNN execution provider; for several players, MoveNet
MultiPose (see `movenet/` and below).

Shipped models (SHA-256). The scripts are all Rust (no Python). They
rebuild the two .tflite models byte for byte; the three ONNX models were
built with the Python originals, and the Rust rebuilds compute the same
values with differently named nodes (see "Rebuilding the models").

| Model | Built by | Calibrated on | SHA-256 |
|---|---|---|---|
| `movenet_heads_512x288.tflite` (LiteRT) | `movenet/build_movenet.sh` step 8 | (`fp16-rescale`: `recordings/quad4`, `recordings/20261021_003822`) | `bb009abed3651b2fbb19812f59f7c69d11547a4a56bdc57c8bc87a6982f2b3bc` |
| `movenet_heads_512x288.hexagon.tflite` | `tools/hexagon/build_model.sh` | the six `recordings/video_*`, `recordings/quad4`, `recordings/20261021_003822` | `bd3674ed3add18bca5e7a714a8f7e9848d5b542e4c45a4d43d436aa5fe9d5237` |
| `pose_detector_w8a16.onnx` | `build_models.sh` | `recordings/20261021_003822` | `c31c6fc2edb31b1381b3df9089160a13208ee9eaedc2a8313551cbdefe77e7b4` |
| `pose_landmarks_w8a16.onnx` | `build_models.sh` | `recordings/20261021_003822` | `c90c565d7d4b887b18f28e3a93e22c852c0d7f87cb1b3b6c17438a11225d10a0` |
| `movenet_multipose_512x288.onnx` | `movenet/build_movenet.sh` | `recordings/quad4`, `recordings/20261021_003822` | `6a9294e2d2bccb5f0aadcf41304d67fb79589c7e61a142aab739355233012603` |

The calibration recordings are local test data (not in the repository).

| Step | Why |
|---|---|
| Densify (`tflite-io densify`, Rust: `tools/tflite-io`) | MediaPipe ships fp16 + sparse weights; quantizers and converters need plain float32 constants. |
| ONNX (`onnx-edit from-tflite`) | ONNX Runtime's QNN EP is the only route found that runs 16-bit activations on v68. |
| Prune (`onnx-edit prune`, Rust: `tools/onnx-edit`) | The segmentation mask and world landmarks are unused. |
| Resize rewrite (`onnx-edit resize-to-conv`) | v68 rejects half-pixel bilinear `Resize`; nearest upsample + edge pad + fixed 3x3 blur is mathematically identical. The edge padding is built from Slice + Concat: as `Pad(mode=edge)` it took ~46% of the landmark model's NPU cycles. |
| Calibration inputs (`pose-eval run-blazepose --calib`, Rust: `tools/pose-eval`) | The float pipeline over a recording; the detector inputs and landmark crops it saw, 800 of each picked as numpy's `default_rng(0)` did. |
| w8a16 quantization (`onnx-quant`, Rust: `tools/onnx-quant`) | v68 has no float support; 8-bit activations ruin landmark accuracy (~20-40% PCK@0.1 vs ~80%). Weights must be signed and symmetric per channel (QNN error 3110 otherwise). |
| Landmark I/O (`onnx-edit npu-io`) | Raw RGBA bytes in (an Android Bitmap's own layout: no per-pixel repacking) and the heatmap left quantized (int16, from when Java ran it: Java has no uint16) out: ~3x less input and 2x less output data per call, ~1 ms less per player. |

Evaluation is `tools/pose-eval` (Rust; `--features ort` for the subcommands
that run models). `pose-eval make-quad` builds a synthetic four-player
recording (four people side by side, from different moments of a
one-player recording) and `pose-eval run-blazepose-quad` / `score-multi`
run and score multi-player tracking on it. `pose-eval run-blazepose` runs
the desktop BlazePose pipeline (detector, ROI, landmarks, heatmap
refinement, hybrid tracking; `tools/pose-eval/src/blazepose.rs`, which
`src/pose/blazepose.rs` follows) over a recording, and `pose-eval score`
scores results against a reference made by `reference.py`
(`pose_landmarker_heavy`, fresh detection on every frame).

## Rebuilding the models

The graph edits are Rust (`tools/onnx-edit`) and so are the calibration
inputs and evaluation (`tools/pose-eval`) and the quantizer
(`tools/onnx-quant`), built by the scripts. Each step makes the same bytes
the earlier Python step did: pose-eval decodes and scales frames with
OpenCV 5's arithmetic (libjpeg-turbo's IDCT and upsampling, `cv2.resize`,
`cv2.warpAffine`) and numpy's float32 `exp`, summation and random picks,
and reproduces the shipped models' calibration arrays byte for byte.
onnx-quant is ONNX Runtime 1.23.2's Python QDQ quantizer as these models
used it (`get_qnn_qdq_config` with min-max calibration, per-channel
symmetric int8 weights, 16-bit activations, output type overrides, then
`quantize`): QNN pre-processing, the calibration ranges (ONNX Runtime's
CPU kernels, graph optimizations off), numpy's scale / zero-point
arithmetic and rounding, and the Q/DQ nodes and initializers with the same
names and order; it rebuilds `pose_detector_w8a16.onnx` and
`pose_landmarks_w8a16.onnx` byte for byte from the same float graphs and
calibration arrays (with ONNX Runtime 1.23.2 or the engine's 1.24.4).

The TFLite steps are Rust too. `tools/tflite-io` reads and writes .tflite
flatbuffers laid out exactly as TensorFlow's Python object API writes them;
its `densify` makes the same bytes `densify.py` (ai-edge-litert 2.3.0)
made for all three models, sparse detector weights included.
`onnx-edit from-tflite` replaces tf2onnx 1.17.0: the same nodes and
operator counts for both BlazePose graphs, MoveNet's NPU graphs identical
in structure after the editing steps (its in-graph decoding, which
`cut-heads` removes, is laid out differently), and every output equal bit
for bit to tf2onnx's on the calibration inputs, as are the calibration
arrays, `float.csv` and the quantized models' outputs downstream. Node and
initializer names differ from tf2onnx's generated ones (`Relu6__7`,
`const_fold_opt__656`, ...), so the rebuilt NPU models compute the same
values as the shipped ones but are not the same bytes. `onnx-edit
litert-model` replaces onnx2tf 1.29.10 and TensorFlow 2.21's TFLite
converter for the LiteRT twin (below) and makes the shipped
`movenet_heads_512x288.tflite` byte for byte; `tools/tflite-io`'s
`equalize` and `hexagon-quantize` replace the hexagon model's Python
(below), also byte for byte. The one step still in Python is the
MediaPipe reference (`reference.py`), which only scores results.

```
tools/npu/build_models.sh recordings/<recording>
```

A recording comes from the app's record mode, with someone playing in front
of the camera: `adb shell am start -n org.dadtainment.app/android.app.NativeActivity
--ei record 150`, then `adb pull` the folder named in the `FrameRecorder`
log line.

## Measured on a Galaxy S21 FE (Snapdragon 888), 2026-10-21

| | Inference | Accuracy vs heavy reference |
|---|---|---|
| MediaPipe full, GPU (fp16) | landmarks ~30 ms | PCK@0.1 82%, wrist err 0.035 torso |
| This pipeline, NPU (w8a16) | detector 3.9 ms, landmarks ~2.3 ms | PCK@0.1 80%, wrist err 0.033 torso |

Use the `power_saver` HTP performance mode: `burst` also holds CPU and bus
clocks high and overheated the phone in under 3 minutes.

# MoveNet MultiPose: one pass for everyone

BlazePose is top-down: one landmark pass per person, so with four players
the NPU runs 120 landmark inferences a second. Google's MoveNet MultiPose
Lightning (Apache-2.0, COCO's 17 keypoints) is bottom-up: one pass over the
whole frame finds everyone, so its cost does not grow with the player count.
The app's default `auto` engine uses BlazePose for one player (better
wrists) and MoveNet (`src/pose/rustpipe/engine.rs`, `src/pose/movenet.rs`) for two or more.

`movenet/build_movenet.sh <recording dir> [...]` downloads the TFLite model
from Kaggle and builds `movenet_multipose_512x288.onnx` (512x288 input,
16:9). The shipped model was built with `recordings/quad4
recordings/20261021_003822`; a rebuild gives bit-identical outputs.

| Step | Why |
|---|---|
| Cut after the head convs (`onnx-edit cut-heads`) | The in-graph decoding uses TopK, GatherND, ... which the NPU lacks. The decoding runs on the CPU: centre peaks, regressed keypoints snapped to the keypoint heatmap, sub-cell offsets (reference: `tools/pose-eval/src/decode.rs`; its Python original `movenet/decode.py` is still used by `tools/litert-int8`). `src/pose/movenet.rs` ports it with a +-8 cell search window (0.5 ms/frame for 4 players). |
| Static shapes (`onnx-edit fold-shapes`, `prep`) + Resize rewrite | Fixed input size; the 2x upsamples go through `resize-to-conv`. |
| Normalization folded into the first conv (`onnx-edit fold-norm`) | `x / 127.5 - 1` on the NPU took ~29% of its cycles; folded exactly, with an explicit border Pad. |
| Box heads dropped, regression pooled to stride 8 (`onnx-edit slim`) | Less output: the regression is only read at a person's centre. |
| Space-to-depth stem, RGBA input (`onnx-edit s2d-stem`) | The 3x3 stride-2 conv on 3 channels ran poorly on the NPU; as SpaceToDepth + a 2x2 conv on 16 channels: 12.3 -> 6.9 ms/frame. RGBA is an Android Bitmap's byte layout. |
| w8a16, uint8 outputs (`pose-eval calib`, `onnx-quant --output-type NAME u8`, `onnx-edit npu-io`) | 8-bit activations break the model (SQNR 10-22 dB); 8-bit outputs halve the bytes returned. |

COCO places shoulders and hips a little differently from BlazePose (which
the game's tuning and the accuracy reference use): `pose-eval fit-offsets`
fits per-joint offsets in torso lengths on the one-player recording; they
are `JOINT_OFFSETS` in `src/pose/movenet.rs`. `pose-eval run-movenet` runs
the model plus the CPU decode over a recording into the results format
that `pose-eval score` and `score-multi` read. (With an 8-bit centre map,
people whose centre scores tie can come out in a different order than
from the original Python, whose numpy sort did not keep ties in order.)

Measured on the S21 FE, `power_saver`, non-debuggable build, 2026-10-21:

| 4 players (quad4) | NPU per frame | Latency | 8-min thermal status | PCK@0.1 |
|---|---|---|---|---|
| BlazePose | ~18 ms | 17 ms | 2 (43.9 C skin) | 91.5% |
| MoveNet 512x288 | 8.4 ms | 11 ms | 1 (41.1 C skin) | 91.8% |

With one player BlazePose is better (91.3% vs 89.0% PCK@0.1, wrist error
0.039 vs 0.047). Caveats: `quad4` is synthetic (four copies of one person
from a one-player recording, side by side), and the joint offsets were
fitted on that same person, so the four-player numbers should be confirmed
on a real multi-person recording.

## The LiteRT twin (Google Tensor and other phones)

`build_movenet.sh` step 8 also writes `app/src/litert/assets/
movenet_heads_512x288.tflite` for `LiteRtMoveNetEngine` (tensor and
universal APKs): the same four heads from the graph before the NPU
rewrites (LiteRT's GPU and NNAPI delegates take the plain bilinear Resize
and refused the rewritten one), with `onnx-edit fp16-rescale` (the two depthwise
convolutions whose outputs reach ~1400 and ~4600 scaled down by a power
of two, the following 1x1 convolutions up: exact, and the S21 FE's GPU
float16 kernels no longer overflow) and `onnx-edit litert-model` (uint8
RGBA input, cast and alpha dropped in the model; float32 weights; NHWC
heads). `litert-model` is the conversion onnx2tf (MIT) and TensorFlow's
TFLite converter did, ported for this graph's ops (`tools/onnx-edit/src/
to_tflite.rs`): weights only transposed, so every constant is the ONNX
graph's bit for bit; the layer names, constant order and conversion
metadata as TensorFlow wrote them, so the file is the shipped one byte for
byte (a few TensorFlow internals that the ONNX graph does not determine
are recorded in that file's header). Its outputs match the ONNX graph
to ~1e-4. On the S21 FE (quad4 replay): GPU 17.5 ms idle / ~25 ms during
play, PCK@0.1 91.8%. See `docs/PLATFORM.md` section 2 for the versions
that did not work.

## The Hexagon DSP model (Snapdragon 855/865)

`tools/hexagon/build_model.sh <recording dir> [...]` builds
`app/src/universal/assets/movenet_heads_512x288.hexagon.tflite` from the
LiteRT twin (`docs/DECISIONS.md` 7c.16): calibration frames from
`pose-eval frames bin`, then `tflite-io equalize` (dead channels zeroed,
cross-layer weight equalization; Nagel et al. 2019) and `tflite-io
hexagon-quantize` (AI Edge Quantizer 0.10.1's static int8 recipe, ported:
int8 per-channel weights, int8 activations whose ranges are the mean over
the frames of each frame's min and max; uint8 RGBA in, float heads out).
Both run the float model on LiteRT's CPU (`libLiteRt` from Google's
ai-edge-litert 2.3.0 wheel, fetched by `tools/hexagon/fetch_litert.sh`;
`tools/tflite-io/src/litert.rs`), with XNNPACK as the Python interpreter
had it, and reproduce the Python originals' activations, the equalized
model and the shipped model byte for byte (on an x86-64 PC: XNNPACK's
kernels depend on the CPU). The shipped model was calibrated on the six
stock `recordings/video_*` recordings (in name order), then
`recordings/quad4` and `recordings/20261021_003822`.

## Laptop models (DirectML)

Laptop play (`src/pose/desktop`, `tools/play_laptop.cmd`) runs the same
engines as the phones on the laptop's GPU through ONNX Runtime's DirectML
execution provider: BlazePose for one player, MoveNet MultiPose for
several. It uses the float graphs these scripts build on the way to the
NPU models, not the w8a16 ones: DirectML runs the quantize/dequantize
pairs poorly (RTX 3060 Laptop: detector 54 ms, landmarks 64 ms, MoveNet
179 ms w8a16, against 1.6, 2.0 and 6 ms float).

| `tools/pose_onnx/` | Built by | Is | SHA-256 |
|---|---|---|---|
| `pose_detector.onnx` | `build_models.sh` step 8 | `det.onnx` (float32, before the NPU rewrites) | `e7b35c8334437cadbca496c802890091bbd13f364d1273a7f469cb3cb8ebfc7c` |
| `pose_landmarks.onnx` | `build_models.sh` step 8 | `lmk_pruned.onnx` (float32, RGB in [0, 1]) | `4250ff4810ac854ce4d04b6fa1edb1d6255e927c43bab8e7bab05387a668f515` |
| `movenet_multipose_512x288.onnx` | `movenet/build_movenet.sh` step 9 | `litert_slim.onnx` (the LiteRT twin's float graph, RGB 0-255, NCHW heads) | `64214495533257c85842cf7996a8fab87b4392613f6b68a515a86c9a530903c2` |

They are ~45 MB, so not in git (`.gitignore`). All three come from steps
before calibration, so they do not depend on the recording the scripts
are given. `play_laptop.cmd` copies them next to
the engine. ONNX Runtime itself comes from Microsoft's NuGet packages
(`tools/fetch_onnxruntime.ps1`).
