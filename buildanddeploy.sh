#!/bin/bash
# Android path B: cargo-ndk + Gradle. Builds the Rust cdylib into jniLibs,
# then lets Gradle package it (no Java: Android's NativeActivity runs the
# library; Gradle adds the flavor's engine runtimes and models and signs),
# installs it and starts it.
set -euo pipefail
source "$(dirname "$0")/game.env"

# The "play" build: optimized Rust and a non-debuggable APK (the build all
# measurements use). BUILD=debug for a debuggable APK.
BUILD="${BUILD:-play}"
# The accelerator family (app/build.gradle flavors): snapdragon (Hexagon
# NPU), tensor (Google Tensor: LiteRT), generic (LiteRT), universal
# (all of them). install.sh picks it from the phone's chip.
FLAVOR="${FLAVOR:-snapdragon}"
APK_PATH="app/build/outputs/apk/$FLAVOR/$BUILD/app-$FLAVOR-$BUILD.apk"
cap() { echo "$(echo "${1:0:1}" | tr '[:lower:]' '[:upper:]')${1:1}"; }
# adb target, e.g. ADB_TARGET="-s <phone-ip>:<port>" for wireless
# debugging (the phone's USB-C port drives the TV in DeX), or -d for USB.
# Default: the only connected device.
ADB_TARGET="${ADB_TARGET:-}"
# The NDK's prebuilt toolchain folder is named after the host OS
# (linux-x86_64, windows-x86_64, darwin-x86_64).
NDK_HOST="$(ls "$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/" | head -n 1)"

echo "=== Step 1: Building Rust Library (arm64; the NPU pose pipeline is arm64-only) ==="
# bevy_embedded_assets lists assets/ in its build script, which cargo does
# not always rerun when files change, and a cached build from an older
# feature set can come back after a Cargo.toml change: the APK then lacks
# assets (text and audio silently missing). Always re-list. (Assets stay at
# the top of assets/: built on Windows, a subfolder path is recorded with a
# backslash that Android does not find.)
cargo clean --release --target aarch64-linux-android -p bevy_embedded_assets
# --lib: the desktop tools (francci_chart) are not built for the phone.
# -P 30: link against the app's minSdk (app/build.gradle), so NDK
# libraries newer than cargo-ndk's default level (camera2ndk, mediandk)
# are found.
cargo ndk -t arm64-v8a -P 30 -o app/src/main/jniLibs build --release --package "$GAME_NAME" --lib

echo "=== Step 2: Copying required C++ standard library ==="
mkdir -p app/src/main/jniLibs/arm64-v8a
cp "$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/$NDK_HOST/sysroot/usr/lib/aarch64-linux-android/libc++_shared.so" app/src/main/jniLibs/arm64-v8a/

echo "=== Step 3: Building APK ==="
# e.g. assembleSnapdragonPlay (no bash-4 ${BUILD^}, for macOS's bash 3.2)
./gradlew "assemble$(cap "$FLAVOR")$(cap "$BUILD")"

echo ""
echo "=========================================================="
echo "=== BUILD COMPLETE ==="
echo "=========================================================="
echo "The generated APK is located at:"
echo "-> $(pwd)/$APK_PATH"
echo "   Size: $(ls -lh "$APK_PATH" | awk '{print $5}')"
echo "=========================================================="
echo ""

echo "=== Step 4: Installing ==="
adb $ADB_TARGET install -r "$APK_PATH"

echo "=== Step 5: Clearing old logs ==="
adb $ADB_TARGET logcat -c

echo "=== Step 6: Starting Application ==="
adb $ADB_TARGET shell am start -n "$GRADLE_PACKAGE/android.app.NativeActivity"

echo "=== Step 7: Following logs (Press Ctrl+C to stop) ==="
adb $ADB_TARGET logcat '*:S' event:V RustStdoutStderr:V PoseTracker:V tflite:V AndroidRuntime:E DEBUG:E "$GRADLE_PACKAGE:V"
