#!/bin/bash
# Compiles the LiteRT MoveNet model into TPU code for a Google Tensor chip,
# on a phone with that chip, with the phone's own vendor compiler, and puts
# the result where the APK picks it up (src/pose/rustpipe/edgetpu.rs):
#   app/src/tensor/assets/edgetpu/<model>_<soc>.bin  (soc from ro.soc.model,
#   e.g. "Tensor G4" -> tensor_g4)
# The vendor service lets only its own apps and the shell compile, hence a
# shell tool (tools/edgetpu-compile). Run once per chip (and again when a
# phone update changes the TPU compiler: the game checks the code against
# the CPU at start and falls back to NNAPI if it no longer fits).
# usage: tools/edgetpu/compile.sh [adb serial]
set -euo pipefail
cd "$(dirname "$0")/../.."
source game.env
# Phone paths stay as they are on Git Bash (not for cargo-ndk's own paths).
adb_() { MSYS_NO_PATHCONV=1 adb ${SERIAL:+-s $SERIAL} "$@"; }
SERIAL="${1:-}"
ADB=adb_
MODEL=app/src/litert/assets/movenet_heads_512x288.tflite

cargo ndk -t arm64-v8a -P 30 build --release --manifest-path tools/edgetpu-compile/Cargo.toml
BIN=tools/edgetpu-compile/target/aarch64-linux-android/release/edgetpu-compile

SOC=$($ADB shell getprop ro.soc.model | tr -d '\r' | tr '[:upper:]' '[:lower:]' | tr ' ' '_')
[ -n "$SOC" ] || { echo "no ro.soc.model on this phone"; exit 1; }
OUT="app/src/tensor/assets/edgetpu/$(basename "$MODEL" .tflite)_$SOC.bin"
mkdir -p "$(dirname "$OUT")"

$ADB push "$BIN" /data/local/tmp/edgetpu-compile > /dev/null
$ADB push "$MODEL" /data/local/tmp/model.tflite > /dev/null
$ADB shell chmod 755 /data/local/tmp/edgetpu-compile
$ADB shell /data/local/tmp/edgetpu-compile /data/local/tmp/model.tflite /data/local/tmp/model_tpu.bin
$ADB pull /data/local/tmp/model_tpu.bin "$OUT" > /dev/null
$ADB shell rm -f /data/local/tmp/edgetpu-compile /data/local/tmp/model.tflite /data/local/tmp/model_tpu.bin
echo "$OUT ($($ADB shell getprop ro.vendor.build.fingerprint | tr -d '\r'))"
