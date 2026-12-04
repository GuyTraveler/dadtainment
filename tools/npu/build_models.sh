#!/bin/bash
# Builds the NPU pose models in app/src/qnn/assets from MediaPipe's
# pose_landmarker_full.task, calibrated on a recording made with the app's
# record mode (--ei record <seconds>). The shipped models were calibrated on
# recordings/20261021_003822. See README.md.
#
# usage: tools/npu/build_models.sh <recording dir>
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
REC="$(cd "$1" && pwd)"
# The Rust graph editor (tools/onnx-edit) and the pose pipeline that makes
# the calibration inputs (tools/pose-eval: ONNX Runtime, target/onnxruntime-dml
# or ORT_DYLIB_PATH), built on first use.
cargo build --quiet --release --manifest-path "$HERE/../onnx-edit/Cargo.toml"
ONNX_EDIT="$HERE/../onnx-edit/target/release/onnx-edit"
# The TFLite reader/writer (tools/tflite-io): densify.
cargo build --quiet --release --manifest-path "$HERE/../tflite-io/Cargo.toml"
TFLITE_IO="$HERE/../tflite-io/target/release/tflite-io"
cargo build --quiet --release --features ort --manifest-path "$HERE/../pose-eval/Cargo.toml"
POSE_EVAL="$HERE/../pose-eval/target/release/pose-eval"
# The QDQ quantizer (tools/onnx-quant; calibration runs ONNX Runtime too).
cargo build --quiet --release --manifest-path "$HERE/../onnx-quant/Cargo.toml"
ONNX_QUANT="$HERE/../onnx-quant/target/release/onnx-quant"
# Intermediates (default target/npu_models).
WORK="${NPU_WORK:-$ROOT/target/npu_models}"
# The NPU models ship only in the Snapdragon and universal APKs.
QNN_ASSETS="$ROOT/app/src/qnn/assets"
# Where the quantized models go (default: straight into the app's assets).
OUT="${NPU_OUT:-$QNN_ASSETS}"
mkdir -p "$WORK"
cd "$WORK"

echo "== 1. MediaPipe's pose model (Apache-2.0), fetched once and pinned by"
echo "      SHA-256: Google only publishes \"latest\", and a silent update would"
echo "      change the rebuilt models. Then unpacked (the .task file is a zip)."
TASK="$WORK/pose_landmarker_full.task"
SHA=4eaa5eb7a98365221087693fcc286334cf0858e2eb6e15b506aa4a7ecdcec4ad
if [ ! -f "$TASK" ]; then
    curl -fsSL -o "$TASK.part" \
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"
    mv "$TASK.part" "$TASK"
fi
GOT=$(sha256sum "$TASK" | cut -d' ' -f1)
[ "$GOT" = "$SHA" ] || { echo "$TASK: SHA-256 $GOT, expected $SHA: Google updated the model; update the hash"; exit 1; }
unzip -o -q "$TASK" -d task

echo "== 2. Dense float32 TFLite (fp16 + sparse weights materialized, signature added)"
"$TFLITE_IO" densify task/pose_detector.tflite det_f32.tflite
"$TFLITE_IO" densify task/pose_landmarks_detector.tflite lmk_f32.tflite

echo "== 3. ONNX"
"$ONNX_EDIT" from-tflite det_f32.tflite det.onnx
"$ONNX_EDIT" from-tflite lmk_f32.tflite lmk.onnx

echo "== 4. NPU-friendly graphs"
# Landmarks: keep landmarks, presence and heatmaps (for refinement); drop
# the segmentation mask and world landmarks.
"$ONNX_EDIT" prune lmk.onnx lmk_pruned.onnx Identity Identity_1 Identity_3
# The v68 NPU rejects half-pixel bilinear Resize: rewrite as equivalent ops.
"$ONNX_EDIT" resize-to-conv det.onnx det_npu.onnx
"$ONNX_EDIT" resize-to-conv lmk_pruned.onnx lmk_npu.onnx

echo "== 5. Calibration inputs from the recording (float pipeline)"
"$POSE_EVAL" run-blazepose "$REC" det_npu.onnx lmk_npu.onnx float.csv \
    --hybrid --calib calib --calib-n 800

echo "== 6. Quantize: int8 weights, int16 activations (w8a16)"
mkdir -p "$OUT"
"$ONNX_QUANT" det_npu.onnx calib/det.npy "$OUT/pose_detector_w8a16.onnx"
"$ONNX_QUANT" lmk_npu.onnx calib/lmk.npy lmk_w8a16.onnx --output-type Identity_3 i16

echo "== 7. Landmark model I/O: raw RGB bytes in, heatmap left quantized out"
# Less data per call (matters with several players). RGBA input is an
# Android Bitmap's own byte layout, so crops need no repacking. The heatmap is int16
# because Java has no unsigned 16-bit buffer type. NpuPoseEngine reads
# the input type and the heatmap's scale/zero point from the model.
"$ONNX_EDIT" npu-io lmk_w8a16.onnx "$OUT/pose_landmarks_w8a16.onnx" \
    --u8-input 1/255 0 --rgba-input --raw-output Identity_3
echo "done: $OUT/pose_detector_w8a16.onnx, $OUT/pose_landmarks_w8a16.onnx"

echo "== 8. The float models for laptop play (src/pose/desktop: the GPU through DirectML)"
LAPTOP_OUT="${LAPTOP_OUT:-$ROOT/tools/pose_onnx}"
mkdir -p "$LAPTOP_OUT"
cp det.onnx "$LAPTOP_OUT/pose_detector.onnx"
cp lmk_pruned.onnx "$LAPTOP_OUT/pose_landmarks.onnx"
echo "done: $LAPTOP_OUT/pose_detector.onnx, $LAPTOP_OUT/pose_landmarks.onnx"
