#!/bin/bash
# Runs a MoveNet model on a phone from adb shell through every route the
# probe knows (ONNX Runtime CPU / QNN DSP / QNN HTP; LiteRT CPU, XNNPACK,
# NNAPI and its devices), dumps the heads of the same frames, and scores
# them against the float model on the desktop.
#
# Needs: the probe built (cargo ndk -t arm64-v8a -P 30 build --release in
# this folder), app/build/aarNative/universal (any universal Gradle build),
# the float MoveNet heads as ONNX (tools/pose_onnx, made by
# tools/npu/movenet/build_movenet.sh; the same graph as the float LiteRT
# model, ~120 dB apart) and test frames from stock recordings only
# (tools/pose-eval: pose-eval frames bin ... video_*). The desktop side
# (tools/pose-eval, built here) runs on ONNX Runtime.
#
# usage: try_on_phone.sh <adb serial> <frames.bin> <work dir> [model.onnx|model.tflite ...]
#   default models: the shipped w8a16 ONNX and the int8 LiteRT model.
set -euo pipefail
SERIAL=$1 FRAMES=$2 WORK=$3
shift 3
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
cargo build --quiet --release --features ort --manifest-path "$ROOT/tools/pose-eval/Cargo.toml"
POSE_EVAL="$ROOT/tools/pose-eval/target/release/pose-eval"
MODELS=("$@")
[ ${#MODELS[@]} -gt 0 ] || MODELS=("$ROOT/app/src/qnn/assets/movenet_multipose_512x288.onnx" "$ROOT/tools/litert-int8/movenet_heads_512x288.a8w8.tflite")
FLOAT="$ROOT/tools/pose_onnx/movenet_multipose_512x288.onnx"
LIBS="$ROOT/app/build/aarNative/universal/arm64-v8a"
ADB="${ADB:-$HOME/android-sdk/platform-tools/adb} -s $SERIAL"
T=/data/local/tmp/qnnprobe
mkdir -p "$WORK"

$ADB shell "mkdir -p $T"
for f in libonnxruntime.so libQnnDsp.so libQnnDspV66Skel.so libQnnDspV66Stub.so libQnnSystem.so libQnnHtp.so \
         libQnnHtpPrepare.so libQnnHtpV68Skel.so libQnnHtpV68Stub.so libtensorflowlite_jni.so; do
    $ADB push "$LIBS/$f" $T/ > /dev/null
done
$ADB push "$HERE/target/aarch64-linux-android/release/qnn-dsp-probe" $T/ > /dev/null
$ADB shell chmod 755 $T/qnn-dsp-probe
$ADB push "$FRAMES" $T/frames.bin > /dev/null
ENV="cd $T; export LD_LIBRARY_PATH=$T; export ADSP_LIBRARY_PATH='$T;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp;/dsp';"
echo "phone: $($ADB shell getprop ro.product.model | tr -d '\r') $($ADB shell getprop ro.soc.model | tr -d '\r')"

[ -f "$WORK/float_ref.bin" ] || "$POSE_EVAL" heads ref "$FLOAT" "$FRAMES" "$WORK/float_ref.bin"
for MODEL in "${MODELS[@]}"; do
    NAME=$(basename "$MODEL")
    $ADB push "$MODEL" "$T/$NAME" > /dev/null
    case "$NAME" in
        *.onnx) ROUTES=(cpu libQnnDsp.so libQnnHtp.so) ;;
        *) ROUTES=(cpu xnnpack:4 nnapi nnapi:qti-dsp nnapi:qti-hta nnapi:qti-default) ;;
    esac
    for R in "${ROUTES[@]}"; do
        OUT="${NAME%.*}_${R//[:.]/_}.bin"
        echo "== $NAME on $R"
        if $ADB shell "$ENV ./qnn-dsp-probe $NAME $R frames.bin $OUT 30" 2>&1 | grep -E "RESULT|FAILED|createUnsignedPD"; then :; fi
        if $ADB shell "[ -s $T/$OUT ]"; then
            $ADB pull "$T/$OUT" "$WORK/$OUT" > /dev/null
            "$POSE_EVAL" heads score "$FLOAT" "$WORK/float_ref.bin" "$MODEL" "$WORK/$OUT" || true
        fi
        $ADB shell "rm -f $T/$OUT"
    done
done
