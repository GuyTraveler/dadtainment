#!/usr/bin/env bash
# Opens every game on a connected phone for a short while and fails if the
# app panicked or died: run it on a phone of each supported family (e.g. a
# Pixel and a Snapdragon) before a release (it catches crashes such as an
# unsupported MSAA setting that only one GPU rejects).
#   tools/phone_smoke.sh <adb serial> [seconds per game]
set -uo pipefail
dev=${1:?adb serial}
secs=${2:-25}
adb="${ADB:-$HOME/android-sdk/platform-tools/adb} -s $dev"
pkg=org.dadtainment.app
log=/sdcard/Android/data/$pkg/files/crashes.log
games=(francci-redux bot-arena climb lost-temple splat-squad skybound mech-city neon-knockout sky-show zombie-party holiday-cheer pet-pals number-garden lily-pond play-place kitchen game-room racing happy-camper popcorn)
count() { MSYS_NO_PATHCONV=1 $adb shell "grep -c '^=== panic' $log 2>/dev/null || echo 0" | tr -d '\r'; }
before=$(count)
$adb shell cmd media_session volume --stream 3 --set 0 >/dev/null 2>&1
fail=0
for g in "${games[@]}"; do
    $adb shell am force-stop $pkg
    $adb shell am start -n $pkg/android.app.NativeActivity --es game "$g" --ez autoplay true >/dev/null
    sleep "$secs"
    pid=$($adb shell pidof $pkg | tr -d '\r')
    now=$(count)
    if [ -z "$pid" ] || [ "$now" != "$before" ]; then
        echo "FAIL $g (pid='${pid}', panics $before -> $now)"
        MSYS_NO_PATHCONV=1 $adb shell "tail -n 12 $log" 2>/dev/null | grep -v '^ *[0-9]*: ' | head -8
        fail=1
        before=$now
    else
        echo "ok $g"
    fi
done
$adb shell am force-stop $pkg
exit $fail
