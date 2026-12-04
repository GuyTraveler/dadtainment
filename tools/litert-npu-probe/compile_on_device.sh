#!/bin/bash
# Compiles the LiteRT MoveNet heads model for a phone's NPU ON THE PHONE,
# from `adb shell` (whose user may use the NPU compiler; apps may only run
# the result), with Google's own LiteRT runtime and the vendor's compiler
# plugin, and saves it as that SoC's asset for the tensor/universal builds:
#   app/src/tensor/assets/movenet_heads_512x288.npu.<soc>.tflite
# (<soc> = ro.soc.model lower-cased, spaces as underscores: tensor_g4).
#
# Google Tensor only so far (Qualcomm and MediaTek compile inside the app
# instead). Needs: the probe built (cargo ndk -t arm64-v8a -P 30 build
# --release in tools/litert-npu-probe) and Google's Maven packages unpacked
# (litert and litert-npu-runtime-google-tensor 2.3.0, Apache-2.0).
#
# usage: compile_on_device.sh <adb serial> <folder with libLiteRt.so,
#        libLiteRtCompilerPlugin_google_tensor.so, libLiteRtDispatch_GoogleTensor.so>
set -euo pipefail
export MSYS_NO_PATHCONV=1
SERIAL=$1
LIBS=$2
HERE="$(cd "$(dirname "$0")" && pwd -W 2>/dev/null || pwd)"
ROOT="$HERE/../.."
ADB="${ADB:-$HOME/android-sdk/platform-tools/adb.exe} -s $SERIAL"
T=/data/local/tmp/litert_compile
MODEL=movenet_heads_512x288.tflite

SOC=$($ADB shell getprop ro.soc.model | tr -d '\r')
ID=$(echo "$SOC" | tr '[:upper:]' '[:lower:]' | sed 's/[^a-z0-9]/_/g')
echo "compiling for $SOC ($ID)"

$ADB shell "rm -rf $T && mkdir -p $T/cache"
for f in "$LIBS"/libLiteRt.so "$LIBS"/libLiteRtCompilerPlugin_google_tensor.so "$LIBS"/libLiteRtDispatch_GoogleTensor.so \
    "$HERE/target/aarch64-linux-android/release/litert-npu-probe" "$ROOT/app/src/litert/assets/$MODEL"; do
  $ADB push "$f" $T/ > /dev/null
done
$ADB shell chmod 755 $T/litert-npu-probe
# Compiles (the cache keeps the result), runs it 30 times and checks it
# against the CPU.
$ADB shell "cd $T && LD_LIBRARY_PATH=$T ./litert-npu-probe $T $MODEL npu 30 $T/cache" | grep -E "compiled in|runs:|max \|"
CACHED=$($ADB shell "find $T/cache -name '*.tflite'" | tr -d '\r' | head -1)
[ -n "$CACHED" ] || { echo "no compiled model in the cache"; exit 1; }
OUT="$ROOT/app/src/tensor/assets/movenet_heads_512x288.npu.$ID.tflite"
$ADB pull "$CACHED" "$OUT" > /dev/null
$ADB shell "rm -rf $T"
echo "saved $OUT"
