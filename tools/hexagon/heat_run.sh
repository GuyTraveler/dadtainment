#!/bin/bash
# A pose-engine run on a phone, for the Hexagon DSP route: starts a game with a forced LiteRT engine, replaying a stock
# recording (4 people) so every run sees the same frames, and every 30 s
# logs thermal status, skin/AP temperatures, the app's CPU use, the render
# frame rate (SurfaceFlinger) and the PoseTracker line (pose rate,
# sensor-to-pose latency, engine timings). The app's own ThermalGuard stays
# in charge (no stricter stop). Restores stay-awake afterwards.
#
# 90 frames are preloaded (all 300 took so long on the S10e that its camera,
# which clocks the replay, failed). Needs the recording in the app's files: adb push recordings/<rec> to
# /sdcard/Android/data/org.dadtainment.app/files/recordings/<rec>.
#
# usage: heat_run.sh <serial> <hexagon|gpu> <game> <seconds> <tag> [recording]
set -uo pipefail
export MSYS_NO_PATHCONV=1
S=$1 ENGINE=$2 GAME=$3 SECS=$4 TAG=$5 REC=${6:-video_kids_dance}
PKG=org.dadtainment.app
FILES=/sdcard/Android/data/$PKG/files
ADB="${ADB:-$HOME/android-sdk/platform-tools/adb} -s $S"
OUT="${OUT:-.}/$TAG.csv"
$ADB shell am force-stop $PKG
$ADB shell "input keyevent KEYCODE_WAKEUP; sleep 1; wm dismiss-keyguard; svc power stayon usb"
sleep 2
if $ADB shell dumpsys window | grep -q "isKeyguardShowing=true"; then echo "the phone is locked: stop"; exit 1; fi
$ADB logcat -c
$ADB shell am start -S -n $PKG/android.app.NativeActivity --es engine litert --es litert "$ENGINE" \
    --es replay "$FILES/recordings/$REC" --ei replaycount 90 --es game "$GAME" --ez autoplay true --es tag "$TAG" > /dev/null
sleep 5
PID=$($ADB shell pidof $PKG | tr -d '\r')
sleep 15
# The app's buffer layer ("<pkg>/android.app.NativeActivity$_<pid>#0").
LAYER=$($ADB shell dumpsys SurfaceFlinger --list | tr -d '\r' | grep -m1 "NativeActivity\$_")
echo "layer: $LAYER"
echo "t_s,thermal_status,skin_c,ap_c,app_cpu_pct,render_fps,posetracker" > "$OUT"
prev_cpu=0; prev_t=0
for ((t = 0; t <= SECS; t += 30)); do
    status=$($ADB shell dumpsys thermalservice | tr -d '\r' | grep -m1 "Thermal Status:" | awk '{print $3}')
    temps=$($ADB shell dumpsys thermalservice | tr -d '\r' | sed -n '/Current temperatures from HAL/,/Current cooling/p')
    # Skin: the first TYPE_SKIN (mType=3) sensor (Galaxy S10e: LRB); AP: the SoC.
    skin=$(echo "$temps" | grep -m1 "mType=3" | sed 's/.*mValue=\([0-9.]*\).*/\1/')
    ap=$(echo "$temps" | grep -m1 "mName=AP," | sed 's/.*mValue=\([0-9.]*\).*/\1/')
    # CPU: utime + stime of the app (clock ticks, 100/s) since the last sample.
    ticks=$($ADB shell cat /proc/$PID/stat 2>/dev/null | awk '{print $14 + $15}')
    now=$($ADB shell cat /proc/uptime | awk '{print $1}')
    cpu=""
    if [ -n "$ticks" ] && [ "$prev_t" != 0 ]; then cpu=$(awk -v a="$ticks" -v b="$prev_cpu" -v x="$now" -v y="$prev_t" 'BEGIN{printf "%.0f", (a-b)/(x-y)}'); fi
    prev_cpu=${ticks:-0}; prev_t=$now
    fps=""
    if [ -n "$LAYER" ]; then
        $ADB shell dumpsys SurfaceFlinger --latency-clear > /dev/null
        sleep 2
        fps=$($ADB shell dumpsys SurfaceFlinger --latency "'$LAYER'" | tr -d '\r' | awk 'NR>1 && $2>0 && $2<9e18 {n++; if (!first) first=$2; last=$2} END {if (n>1) printf "%.1f", (n-1)/((last-first)/1e9)}')
    fi
    pose=$($ADB logcat -d -s PoseTracker | tr -d '\r' | grep "results" | tail -1 | sed 's/.*PoseTracker: //' | tr ',' ';')
    # The game's own count (launcher.rs "rendered N frames/s").
    rendered=$($ADB logcat -d | tr -d '\r' | grep "rendered .* frames/s" | tail -1 | sed 's/.*rendered \([0-9.]*\) frames.*/\1/')
    echo "$t,$status,$skin,$ap,$cpu,$fps/$rendered,$pose" | tee -a "$OUT"
    if ! $ADB shell pidof $PKG > /dev/null; then echo "the app stopped"; break; fi
    sleep 26
done
$ADB logcat -d > "${OUT%.csv}.logcat.txt"
$ADB shell am force-stop $PKG
$ADB shell svc power stayon false
