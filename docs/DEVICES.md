# Supported devices

DadTainment supports a phone only if it has **both**:

1. **A wired TV output**: Samsung DeX, Motorola Ready For, Android 16
   desktop mode (Pixel 8 and later), or at least DisplayPort over USB-C.
   Wireless output (wireless DeX, Miracast) adds too much latency for a
   motion game and is not supported.
2. **An AI accelerator we can actually use**: its runtime and toolkit are
   obtainable, our pose model compiles for it, and we may ship it.

`install.sh` and the app (`src/platform/device.rs`, shown on the home screen)
apply this table. `FORCE=1 ./install.sh` installs on anything else.

## Accelerator paths

| Chip family | Path | Status |
|---|---|---|
| Qualcomm Snapdragon, Hexagon v68+ (888 and the 8-series since) | ONNX Runtime + QNN execution provider (QNN libraries ship inside ORT's package; Qualcomm's AI Stack License) | **Supported**; in use on the S21 FE |
| Google Tensor G4 | LiteRT NPU route: CompiledModel + Google's Tensor dispatch (Maven, Apache-2.0) running a model compiled on a G4 phone from `adb shell` (`tools/litert-npu-probe/compile_on_device.sh`); NNAPI as the fallback | **Supported** (Pixel 9a: 3.7 ms run, latency equal to NNAPI, half its skin warming). Apps may run compiled TPU code but not compile it. |
| Google Tensor G3 | NNAPI driver `google-edgetpu`; the NPU route if a G3 model is compiled the same way | Conditional (untested) |
| Google Tensor G5/G6 | The same NPU route (Google documents G5/G6 for LiteRT's Tensor SDK), with a model compiled on such a phone or by the Tensor SDK (sign-up); LiteRT GPU meanwhile (AI Hub: 26 ms on a Pixel 10) | Ready in code; needs a model per chip |
| Qualcomm SM8450 and newer (FP16 NPUs) | LiteRT's Qualcomm route (compiles in the app) is a future alternative to ONNX Runtime QNN; needs QNN libraries >= the 2.51 runtime | Not packaged: no such phone to verify (the S21 FE's v68 has no FP16) |
| MediaTek Dimensity 9300/9400 | LiteRT MediaTek NPU (AOT/JIT) | Not yet: almost no Dimensity phones have wired video out (Galaxy Tab S10+/Ultra do) |
| Samsung Exynos 2500/2600 | LiteRT Exynos | Not yet: SDK access unconfirmed |
| Qualcomm Snapdragon 855/865 (Hexagon v66 DSP) | Universal build: TensorFlow's Hexagon delegate (Apache-2.0) with Qualcomm's signed `hexagon_nn` DSP library and an 8-bit model made for it (`tools/hexagon`): S10e 24.9 ms in game, 8% of a core, PCK@0.1 95.3% vs float; vs the GPU 29.8 vs 26 poses/s, 114 vs 138 ms sensor to pose, but the same skin warming in a 10-minute Skybound run. The DSP library is under Qualcomm's PKLA, accepted for testing only: kept out of git (`app/src/hexagon-local`), packaged when present | **Conditional**: DSP in local test builds, else the GPU (~30 ms); shipping it would need the PKLA's terms met and an EULA. S20 FE 5G (SM-G781V, 865, Android 13, 2026-11-12): the same build picks the DSP itself (22 ms/frame, 30 poses/s, 105 ms sensor to pose, logits 18.1 dB from the CPU's). Its firmware has an older `libhexagon_nn_skel.so` in /vendor/lib/rfsa/adsp, but it can't stand in for ours: the app may not read that folder and the delegate asks for its own `_v66` version |
| Exynos 2400 and older, Kirin, others | none usable | Unsupported (GPU fallback only) |

## Measured and profiled (pose model, inference only)

Qualcomm AI Hub, real hosted devices, our MoveNet heads model quantized
like the shipped one (int8 weights, int16 activations), compiled for each
NPU (`tools/devices/aihub_profile.py`), 2026-10-23:

| Device | Chip | Inference | On |
|---|---|---|---|
| Galaxy S21 FE (ours, in app) | Snapdragon 888 | 8.4 ms | NPU |
| Galaxy S22 | 8 Gen 1 | 2.25 ms | NPU (all 172 ops) |
| Galaxy Tab S8 | 8 Gen 1 | 2.22 ms | NPU |
| Xiaomi 12 | 8 Gen 1 | 2.64 ms | NPU |
| Galaxy S23 | 8 Gen 2 | 1.84 ms | NPU |
| Galaxy S24 | 8 Gen 3 | 1.35 ms | NPU |
| Galaxy S25 | 8 Elite | 1.10 ms | NPU |
| Pixel 9a (ours, in app) | Tensor G4 | 3.4-5 ms | TPU via NNAPI |
| Pixel 9 | Tensor G4 | 10.9 ms | GPU (AI Hub cannot reach the TPU) |
| Pixel 10 | Tensor G5 | 26.3 ms | GPU |

(AI Hub's own Galaxy S21 image lacked the QNN runtime, so the 888 figure
is our in-app measurement, which also includes I/O.)

Heat: on the S21 FE the pose engine is ~1/4 of the game's heat (camera,
rendering and DeX composition ~3/4, plus a fixed ~0.85 core of Samsung's
camera service). Newer Snapdragons run the model 4-8x faster, so their
share drops further. The Pixel 9a held thermal status 0 through a 3-minute
4-player run on its own screen (skin 30.1 -> 34.5 C); a docked run is
pending.

## Candidate devices

**Tier 1 (supported):** Galaxy S21/S21 FE (Snapdragon models), S22 family
(US/CN/IN), S23 family (all regions), S24 Ultra (all) and S24/S24+
(US/CN/JP), S25 family, S26 Ultra (all) and S26/S26+ (US/CN/JP), Z Fold
4-7, Tab S8/S9 (not FE).

**Tier 2 (likely; verify on a real device):** Motorola edge 30 Pro / edge+
2022 / edge 40 Pro / ThinkPhone (Ready For), Sony Xperia 1 V/1 VI/5 V, ASUS
ROG Phone 8 / 9 FE, OnePlus 12 (mirroring only), Galaxy S23 FE (US), Tab
S10+/Ultra (MediaTek path to build), Z Flip7 / S26 non-US (Exynos path).

**Supported (Pixel):** Tensor G4 phones (Pixel 9/9a/9 Pro) on Android 16:
the TPU through LiteRT's NPU route, TV output from desktop mode.

**Conditional:** Galaxy S10/S10e/S10+ (US/CN Snapdragon 855) and S20
family/S20 FE (Snapdragon 865): the Hexagon DSP in a universal test
build with Qualcomm's DSP library (verified on the S10e), else the GPU;
Pixel 8 (G3: TPU through NNAPI while it lasts, GPU
fallback), Pixel 10 (GPU, or the Tensor SDK if Google approves), and G4
phones before Android 16 (no TV output).

**Unsupported:** Exynos 2400 phones (S24/S24+ outside US/CN/JP, S24 FE,
S25 FE), Galaxy A series and FE tablets (no video out), Pixel 7 and older
(no video out), Motorola razr 50 (no wired out), Huawei (no usable path).

Sources: Samsung's DeX device list, LiteRT's NPU support tables,
Qualcomm AI Hub's device list and Android's desktop-mode documentation.
