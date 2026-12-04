#!/bin/bash
# Builds the NPU MoveNet MultiPose model (app/src/qnn/assets/
# movenet_multipose_512x288.onnx) from Google's MoveNet MultiPose Lightning
# TFLite (Apache-2.0), calibrated on recordings made with the app's record
# mode. The shipped model was calibrated on recordings/quad4 and
# recordings/20261021_003822, in that order. See ../README.md.
#
# usage: tools/npu/movenet/build_movenet.sh <recording dir> [...]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
NPU="$(cd "$HERE/.." && pwd)"
ROOT="$(cd "$NPU/../.." && pwd)"
RECS=()
for r in "$@"; do RECS+=("$(cd "$r" && pwd)"); done
[ ${#RECS[@]} -gt 0 ] || { echo "usage: $0 <recording dir> [...]"; exit 1; }
# The Rust graph editor (tools/onnx-edit; fold-shapes and fp16-rescale run
# ONNX Runtime: target/onnxruntime-dml, or ORT_DYLIB_PATH) and the
# calibration frames (tools/pose-eval), built on first use.
cargo build --quiet --release --features ort --manifest-path "$NPU/../onnx-edit/Cargo.toml"
ONNX_EDIT="$NPU/../onnx-edit/target/release/onnx-edit"
# The TFLite reader/writer (tools/tflite-io): densify.
cargo build --quiet --release --manifest-path "$NPU/../tflite-io/Cargo.toml"
TFLITE_IO="$NPU/../tflite-io/target/release/tflite-io"
cargo build --quiet --release --manifest-path "$NPU/../pose-eval/Cargo.toml"
POSE_EVAL="$NPU/../pose-eval/target/release/pose-eval"
# The QDQ quantizer (tools/onnx-quant; calibration runs ONNX Runtime too).
cargo build --quiet --release --manifest-path "$NPU/../onnx-quant/Cargo.toml"
ONNX_QUANT="$NPU/../onnx-quant/target/release/onnx-quant"
# Intermediates (default target/movenet_models).
WORK="${NPU_WORK:-$ROOT/target/movenet_models}"
# Where the model goes (default: straight into the app's assets).
OUT="${NPU_OUT:-$ROOT/app/src/qnn/assets}"
# Model input size (16:9, multiples of 32) and calibration frames per recording.
W=512 H=288 CALIB_FRAMES=150
mkdir -p "$WORK" "$OUT"
cd "$WORK"

echo "== 1. MoveNet MultiPose Lightning (float16 TFLite) from Kaggle"
# https://www.kaggle.com/models/google/movenet/tfLite/multipose-lightning-tflite-float16
# (formerly tfhub.dev/google/lite-model/movenet/multipose/lightning/tflite/float16/1)
TFLITE_SHA256=d4489f89e6bd6777a8b9a1a16189832131f84ff90d82fae729e670b84d7948dd
if [ ! -f 1.tflite ]; then
    curl -fsSL -o movenet.tar.gz \
        "https://www.kaggle.com/api/v1/models/google/movenet/tfLite/multipose-lightning-tflite-float16/1/download"
    # --force-local (GNU tar on Windows: "C:" is not a remote host) is not
    # accepted by bsdtar (macOS).
    tar --version 2>/dev/null | grep -q GNU && TAR_LOCAL=--force-local || TAR_LOCAL=
    tar -xzf movenet.tar.gz $TAR_LOCAL
fi
SUM=$(sha256sum 1.tflite | cut -d' ' -f1)
[ "$SUM" = "$TFLITE_SHA256" ] || { echo "1.tflite: SHA-256 $SUM, expected $TFLITE_SHA256"; rm -f 1.tflite; exit 1; }

echo "== 2. Dense float32 TFLite, then ONNX"
"$TFLITE_IO" densify 1.tflite movenet_f32.tflite
"$ONNX_EDIT" from-tflite movenet_f32.tflite movenet.onnx

echo "== 3. Cut after the head convs, fixed ${W}x${H} input, static shapes"
"$ONNX_EDIT" cut-heads movenet.onnx cut.onnx $W $H > /dev/null
"$ONNX_EDIT" fold-shapes cut.onnx folded.onnx > /dev/null
"$ONNX_EDIT" prep folded.onnx prep.onnx
"$ONNX_EDIT" resize-to-conv prep.onnx npu.onnx

echo "== 4. Normalization folded into the first conv; box heads dropped"
"$ONNX_EDIT" fold-norm npu.onnx norm.onnx
"$ONNX_EDIT" prune norm.onnx heads.onnx center kpt_heatmap kpt_offset kpt_regress

echo "== 5. Regression pooled to stride 8; space-to-depth stem with RGBA input"
"$ONNX_EDIT" slim heads.onnx slim.onnx
"$ONNX_EDIT" s2d-stem slim.onnx s2d.onnx

echo "== 6. Quantize: int8 weights, int16 activations, uint8 outputs"
"$POSE_EVAL" calib calib.npy $W $H $CALIB_FRAMES "${RECS[@]}" --rgba
"$ONNX_QUANT" s2d.onnx calib.npy q.onnx --output-type center u8 --output-type kpt_heatmap u8 \
    --output-type kpt_offset u8 --output-type kpt_regress u8

echo "== 7. uint8 input; outputs left quantized (scale/zero point in metadata)"
"$ONNX_EDIT" npu-io q.onnx "$OUT/movenet_multipose_${W}x${H}.onnx" --u8-input 1 0 \
    --raw-output center --raw-output kpt_heatmap --raw-output kpt_offset --raw-output kpt_regress
echo "done: $OUT/movenet_multipose_${W}x${H}.onnx"

echo "== 8. Float TFLite of the same heads for LiteRT (Google Tensor / GPU phones)"
# From before the NPU rewrites (step 3's resize_to_conv, step 4's
# normalization fold): LiteRT's GPU and NNAPI delegates take the plain
# bilinear Resize, and rejected the rewritten graph.
LITERT_OUT="${LITERT_OUT:-$ROOT/app/src/litert/assets}"
mkdir -p "$LITERT_OUT"
"$ONNX_EDIT" prune prep.onnx litert_heads.onnx center kpt_heatmap kpt_offset kpt_regress
"$ONNX_EDIT" slim litert_heads.onnx litert_slim.onnx
"$ONNX_EDIT" fp16-rescale litert_slim.onnx litert_fp16.onnx "${RECS[@]}"
# uint8 RGBA input (an Android Bitmap's bytes; cast, alpha dropped), float32
# weights, NHWC heads: onnx-edit litert-model (the TFLite converter path
# onnx2tf took, in Rust; the same bytes).
"$ONNX_EDIT" litert-model litert_fp16.onnx "$LITERT_OUT/movenet_heads_${W}x${H}.tflite"
echo "done: $LITERT_OUT/movenet_heads_${W}x${H}.tflite"

echo "== 9. The same float heads as ONNX for laptop play (src/pose/desktop, DirectML)"
LAPTOP_OUT="${LAPTOP_OUT:-$ROOT/tools/pose_onnx}"
mkdir -p "$LAPTOP_OUT"
cp litert_slim.onnx "$LAPTOP_OUT/movenet_multipose_${W}x${H}.onnx"
echo "done: $LAPTOP_OUT/movenet_multipose_${W}x${H}.onnx"
