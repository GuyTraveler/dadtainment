#!/usr/bin/env bash
# Runs the LiteRT MoveNet engine with a given model and accelerator on a
# phone, on the 4-player replay (quad4), for a short while, and prints the
# engine's choice and per-stage timings.
#
# Needs an APK with LiteRT in it (the tensor, generic or universal flavor:
# the snapdragon flavor has no LiteRT) and recordings/quad4 in the app's
# files/recordings on the phone. Nothing in the app is changed: the model
# is pushed to files/models and picked with --es litertmodel.
#
# usage: tools/litert-int8/try_on_phone.sh <adb serial> <model.tflite|asset name> <nnapi|gpu|cpu|""> [seconds] [tag]
#   e.g. tools/litert-int8/try_on_phone.sh R5CT102QX0K tools/litert-int8/movenet_heads_512x288.a8w8.tflite nnapi 60
set -euo pipefail
export MSYS_NO_PATHCONV=1  # Git Bash on Windows: keep /sdcard/... paths as they are
S="$1"; MODEL="$2"; ACC="$3"; SECS="${4:-60}"; TAG="${5:-litert_$ACC}"
PKG=org.dadtainment.app
FILES=/sdcard/Android/data/$PKG/files
ADB="adb -s $S"
if [ -f "$MODEL" ]; then
    $ADB push "$MODEL" "$FILES/models/$(basename "$MODEL")" > /dev/null
    MODEL="$FILES/models/$(basename "$MODEL")"
fi
$ADB shell am force-stop $PKG
# The camera (which clocks the replay) needs the screen on and unlocked;
# keep it on for the run (restored below; assumes it was off, the default).
$ADB shell "input keyevent KEYCODE_WAKEUP; sleep 1; wm dismiss-keyguard; svc power stayon true"
sleep 2
# NNAPI's own log of which driver runs each partition (a debug property;
# cleared again below).
$ADB shell setprop debug.nn.vlog compilation,execution || true
$ADB logcat -c
$ADB shell am start -S -n $PKG/android.app.NativeActivity \
    --es engine litert ${ACC:+--es litert "$ACC"} --es litertmodel "$MODEL" \
    --es replay "$FILES/recordings/quad4" --ei replayfirst 0 --ei replaycount 300 --es game popcorn --ez autoplay true --es tag "$TAG" > /dev/null
sleep "$SECS"
$ADB logcat -d > "/tmp/$TAG.logcat.txt" 2>/dev/null || $ADB logcat -d > "$TAG.logcat.txt"
$ADB shell am force-stop $PKG
$ADB shell setprop debug.nn.vlog "''" || true
$ADB shell svc power stayon false
LOG="/tmp/$TAG.logcat.txt"; [ -f "$LOG" ] || LOG="$TAG.logcat.txt"
PID=$(grep -m1 "MoveNet (LiteRT" "$LOG" | awk '{print $3}')
grep -E " ${PID:-x} " "$LOG" | grep -E "LiteRtEngines|MoveNet \(LiteRT|rustpipe|PoseTracker" | cut -c1-400 | tail -25
echo "-- NNAPI partitions (if any):"
grep -iE "ExecutionPlan|partition|qti|SampleDriver|nnapi-reference|device " "$LOG" | grep -v "^--" | sort | uniq -c | sort -rn | head -15
echo "full log: $LOG"
