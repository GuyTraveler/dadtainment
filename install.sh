#!/bin/bash
# Installs DadTainment on a connected Android phone, picking the APK built for its
# chip (docs/PLATFORM.md section 3):
#   Qualcomm Snapdragon -> snapdragon (Hexagon NPU)
#   Google Tensor       -> tensor (LiteRT: TPU, else NNAPI or the GPU)
#   anything else       -> generic (LiteRT: GPU, else CPU)
# The APKs come from buildanddeploy.sh (FLAVOR=..., BUILD=play) or a release
# folder (APK_DIR). Grants the camera permission and prints the setup steps.
#
# usage: ./install.sh [adb serial]      (FLAVOR=... to override the choice)
set -euo pipefail
cd "$(dirname "$0")"
source ./game.env
BUILD="${BUILD:-play}"
APK_DIR="${APK_DIR:-app/build/outputs/apk}"
ADB=(adb)
[ $# -gt 0 ] && ADB=(adb -s "$1")

count=$(adb devices | grep -c -w "device$" || true)
if [ $# -eq 0 ] && [ "$count" -ne 1 ]; then
    echo "Connect exactly one phone (adb devices lists $count), or pass its serial."
    echo "Wireless: Developer options > Wireless debugging, then adb pair / adb connect."
    exit 1
fi
prop() { "${ADB[@]}" shell getprop "$1" | tr -d '\r'; }

manufacturer=$(prop ro.soc.manufacturer)
model=$(prop ro.soc.model)
device="$(prop ro.product.manufacturer) $(prop ro.product.model)"
abi=$(prop ro.product.cpu.abi)
sdk=$(prop ro.build.version.sdk)
echo "Phone: $device, $manufacturer $model, $abi, Android API $sdk"
[ "$abi" = "arm64-v8a" ] || { echo "Needs a 64-bit ARM phone (arm64-v8a)."; exit 1; }
[ "$sdk" -ge 30 ] || { echo "Needs Android 11 (API 30) or newer."; exit 1; }

# Supported phones (docs/DEVICES.md; src/platform/device.rs applies the same):
# a wired TV output and an AI accelerator we can use. FORCE=1 installs
# anyway (e.g. to try another phone).
has() { "${ADB[@]}" shell pm list packages "$1" | tr -d '\r' | grep -qx "package:$1"; }
tv="needs a USB-C video (DisplayPort) connection"
has com.sec.android.desktopmode.uiservice && tv="Samsung DeX"
has com.motorola.mobiledesktop && tv="Motorola Ready For"
case "$model" in
    SM8350|SM8450|SM8475|SM8550|SM8650|SM8750|SM8850) support=supported; why="Snapdragon $model NPU, $tv" ;;
    # Hexagon v66 DSP: the universal build's Hexagon route, only with
    # Qualcomm's DSP library packaged locally (README, "Qualcomm libraries").
    SM8150|SM8150P|SM8250|SM8250P|SM8250-AB|SM8250-AC)
        support=conditional; why="Snapdragon $model DSP (universal build with Qualcomm's DSP library, else the GPU), $tv" ;;
    *)
        if [ "$(echo "$manufacturer" | tr '[:upper:]' '[:lower:]')" = google ]; then
            if [[ "$model" == *G4* ]] && [ "$sdk" -ge 36 ]; then
                support=supported; why="Google $model TPU (LiteRT), Android desktop mode"
            elif [[ "$model" == *G4* ]]; then
                support=conditional; why="Google $model: TV output needs Android 16 desktop mode"
            else
                support=conditional; why="Google $model: no TPU model for this chip yet (NNAPI or the GPU)"
            fi
        else
            support=unsupported; why="$manufacturer $model has no AI accelerator DadTainment can use"
        fi ;;
esac
case "$support" in
    supported) [[ "$tv" == needs* ]] && support=conditional; echo "Support: $support ($why)" ;;
    conditional) echo "Support: conditional ($why)" ;;
    *) echo "Not supported: $why."; [ "${FORCE:-0}" = 1 ] || { echo "(FORCE=1 to install anyway.)"; exit 1; } ;;
esac

if [ -z "${FLAVOR:-}" ]; then
    case "$(echo "$manufacturer" | tr '[:upper:]' '[:lower:]')" in
        qti|qualcomm) case "$model" in SM8150*|SM8250*) FLAVOR=universal ;; *) FLAVOR=snapdragon ;; esac ;;
        google) FLAVOR=tensor ;;
        *) FLAVOR=generic ;;
    esac
fi
apk="$APK_DIR/$FLAVOR/$BUILD/app-$FLAVOR-$BUILD.apk"
if [ ! -f "$apk" ]; then
    # A release folder may hold only the universal APK.
    universal="$APK_DIR/universal/$BUILD/app-universal-$BUILD.apk"
    [ -f "$universal" ] || { echo "No $apk: build it with FLAVOR=$FLAVOR ./buildanddeploy.sh"; exit 1; }
    echo "No $FLAVOR APK; using the universal one."
    apk="$universal"
fi
echo "Installing $apk"
"${ADB[@]}" install -r "$apk"
"${ADB[@]}" shell pm grant "$GRADLE_PACKAGE" android.permission.CAMERA

cat <<'EOF'

Installed. To play on a TV:
  - Samsung: connect the TV (USB-C to HDMI, or wireless DeX), start DeX,
    open the app from the DeX taskbar and maximize its window.
  - Other phones (Android 16+ desktop mode, or screen mirroring): open the
    app on the external display.
  - Stand the phone on its edge facing the room, rear camera towards the
    players, 2-3 m back. Keep it out of direct sun and off soft surfaces:
    it needs air around it (the game lowers its effects when the phone warms
    up, and pauses before it gets hot).
EOF
