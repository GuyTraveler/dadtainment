#!/bin/bash
# Builds the 8-bit MoveNet model for the Snapdragon 855/865's Hexagon DSP
# (src/pose/rustpipe/hexagon.rs):
# app/src/universal/assets/movenet_heads_512x288.hexagon.tflite, from the
# float LiteRT model (app/src/litert/assets/movenet_heads_512x288.tflite,
# MoveNet MultiPose Lightning, Apache-2.0). See docs/DECISIONS.md 7c.16.
#
#   1. Calibration frames, scaled as the phone does (640x360, then
#      512x288), from tools/pose-eval: 12 per recording for the
#      equalization, 24 per recording for the quantization ranges.
#   2. tflite-io equalize: dead channels zeroed (weights 0, bias -1),
#      cross-layer weight equalization (activation ranges evened out where
#      no ReLU6 sits between two convolutions: --act-alpha 1).
#   3. tflite-io hexagon-quantize: AI Edge Quantizer's static int8 recipe
#      (int8 per-channel weights, int8 activations; ranges = the mean over
#      the frames of each frame's min and max), uint8 RGBA in, float out.
# Steps 2 and 3 run the float model on LiteRT's CPU (libLiteRt from Google's
# ai-edge-litert 2.3.0, downloaded by fetch_litert.sh; or LITERT_LIB).
# All Rust; the same bytes the Python originals (archived) made.
#
# The shipped model was calibrated on the six stock recordings
# (recordings/video_*, in name order), then recordings/quad4 and
# recordings/20261021_003822; a rebuild with those gives the same bytes
# (on an x86-64 PC like the one that built it: LiteRT's XNNPACK kernels
# depend on the CPU's instruction set).
#
# usage: tools/hexagon/build_model.sh <recording dir> [...]
#   HEXAGON_OUT: output folder (default app/src/universal/assets)
#   HEXAGON_SRC: the float model (default the app's LiteRT model)
#   HEXAGON_WORK: intermediates (default target/hexagon_model)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
RECS=()
for r in "$@"; do RECS+=("$(cd "$r" && pwd)"); done
[ ${#RECS[@]} -gt 0 ] || { echo "usage: $0 <recording dir> [...]"; exit 1; }
cargo build --quiet --release --manifest-path "$ROOT/tools/tflite-io/Cargo.toml"
TFLITE_IO="$ROOT/tools/tflite-io/target/release/tflite-io"
cargo build --quiet --release --manifest-path "$ROOT/tools/pose-eval/Cargo.toml"
POSE_EVAL="$ROOT/tools/pose-eval/target/release/pose-eval"
export LITERT_LIB="${LITERT_LIB:-$("$HERE/fetch_litert.sh" | tail -1)}"
SRC="${HEXAGON_SRC:-$ROOT/app/src/litert/assets/movenet_heads_512x288.tflite}"
OUT="${HEXAGON_OUT:-$ROOT/app/src/universal/assets}"
WORK="${HEXAGON_WORK:-$ROOT/target/hexagon_model}"
mkdir -p "$WORK" "$OUT"

echo "== 1. Calibration frames"
"$POSE_EVAL" frames bin "$WORK/frames_eq.bin" 12 0.25 "${RECS[@]}"
"$POSE_EVAL" frames bin "$WORK/frames_q.bin" 24 0.25 "${RECS[@]}"

echo "== 2. Dead channels zeroed, weights equalized"
"$TFLITE_IO" equalize "$SRC" "$WORK/equalized.tflite" "$WORK/frames_eq.bin" --act-alpha 1.0

echo "== 3. Static int8 quantization, uint8 RGBA in, float out"
"$TFLITE_IO" hexagon-quantize "$WORK/equalized.tflite" "$OUT/movenet_heads_512x288.hexagon.tflite" \
    "$WORK/frames_q.bin"
echo "done: $OUT/movenet_heads_512x288.hexagon.tflite"
