#!/bin/bash
# Environment setup + verification for building DadTainment.
#
#   ./setup_env.sh --check   -> only report what is present/missing (no sudo, no installs)
#   ./setup_env.sh           -> check everything, install/fix only what is missing
#
# Covers:
#   cargo run / cargo test  (native toolchain + Bevy system libs, Linux)
#   the games               (rust target wasm32-unknown-unknown; see the
#                            dadtainment-games repository)
#   buildanddeploy.sh       (cargo-ndk, Java for Gradle, Android SDK/NDK,
#                            your own debug keystore)

set -u
cd "$(dirname "$0")"

CHECK_ONLY=0
[ "${1:-}" == "--check" ] && CHECK_ONLY=1

NDK_VERSION="26.1.10909125"
ANDROID_HOME="${ANDROID_HOME:-$HOME/android-sdk}"
KEYSTORE="${KEYSTORE:-$HOME/.android/debug.keystore}"  # your own debug keystore (Gradle signs with it)

MISSING=0
ok()   { printf "  [ OK ] %s\n" "$1"; }
bad()  { printf "  [MISS] %s\n" "$1"; MISSING=$((MISSING+1)); }
have() { command -v "$1" &>/dev/null; }

# Detect package manager (Debian/Ubuntu apt vs Fedora dnf)
if have apt-get; then PM="apt"; elif have dnf; then PM="dnf"; else PM="none"; fi

# ---------------------------------------------------------------------------
echo "=== 1. Native build (cargo run) ==="
have cc         && ok "C compiler (cc)"        || bad "C compiler        ($PM: build-essential / gcc gcc-c++)"
have pkg-config && ok "pkg-config"             || bad "pkg-config"
have cmake      && ok "cmake"                  || bad "cmake"

# Bevy's system libraries, checked via pkg-config: "pkgconfig-name|apt pkg|dnf pkg"
SYSLIBS="x11|libx11-dev|libX11-devel
alsa|libasound2-dev|alsa-lib-devel
libudev|libudev-dev|systemd-devel
wayland-client|libwayland-dev|wayland-devel
xkbcommon|libxkbcommon-dev|libxkbcommon-devel"
if have pkg-config; then
    while IFS='|' read -r lib aptpkg dnfpkg; do
        if pkg-config --exists "$lib"; then ok "lib: $lib"; else bad "lib: $lib   (apt: $aptpkg / dnf: $dnfpkg)"; fi
    done <<< "$SYSLIBS"
else
    bad "system libs unknown (pkg-config missing)"
fi

echo "=== 2. Rust toolchain ==="
have rustup && ok "rustup" || bad "rustup (https://rustup.rs)"
have cargo  && ok "cargo"  || bad "cargo"
if have rustup && rustup target list --installed 2>/dev/null | grep -q wasm32-unknown-unknown; then
    ok "rust target wasm32-unknown-unknown (games)"
else
    bad "rust target wasm32-unknown-unknown (games)"
fi

echo "=== 3. Android APK (buildanddeploy.sh) ==="
if have rustup && rustup target list --installed 2>/dev/null | grep -q aarch64-linux-android; then
    ok "rust target aarch64-linux-android"
else
    bad "rust target aarch64-linux-android"
fi
have cargo-ndk && ok "cargo-ndk" || bad "cargo-ndk (cargo install cargo-ndk)"
have java      && ok "java (Gradle)" || bad "java  (apt: openjdk-21-jdk-headless / dnf: java-21-openjdk-headless)"
have wget      && ok "wget"  || bad "wget"
have unzip     && ok "unzip" || bad "unzip"

[ -d "$ANDROID_HOME" ]                          && ok "Android SDK dir ($ANDROID_HOME)" || bad "Android SDK dir ($ANDROID_HOME)"
[ -x "$ANDROID_HOME/platform-tools/adb" ]       && ok "adb (platform-tools)"            || bad "adb (sdkmanager platform-tools)"
[ -d "$ANDROID_HOME/ndk/$NDK_VERSION" ]         && ok "NDK $NDK_VERSION"                || bad "NDK $NDK_VERSION"
[ -f "$KEYSTORE" ]                              && ok "debug keystore ($KEYSTORE)"      || bad "debug keystore ($KEYSTORE): your own, made below"

echo ""
if [ "$MISSING" -eq 0 ]; then
    echo "All checks passed."
    exit 0
fi
echo "$MISSING requirement(s) missing."
if [ "$CHECK_ONLY" -eq 1 ]; then
    echo "Run ./setup_env.sh (without --check) to install the missing pieces."
    exit 1
fi

# ---------------------------------------------------------------------------
echo ""
echo "=== Installing missing requirements ==="
set -e

if [ "$PM" == "apt" ]; then
    sudo apt-get update
    sudo apt-get install -y \
        build-essential pkg-config cmake curl wget unzip \
        libx11-dev libasound2-dev libudev-dev libwayland-dev libxkbcommon-dev \
        openjdk-21-jdk-headless
elif [ "$PM" == "dnf" ]; then
    sudo dnf install -y \
        gcc gcc-c++ pkg-config cmake curl wget unzip \
        libX11-devel alsa-lib-devel systemd-devel wayland-devel libxkbcommon-devel \
        java-21-openjdk-headless
else
    echo "No supported package manager (apt/dnf) found - install system packages manually."
fi

if ! have rustup; then
    echo "Installing Rust..."
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
    source "$HOME/.cargo/env"
fi

echo "Adding Rust targets..."
rustup target add wasm32-unknown-unknown aarch64-linux-android

have cargo-ndk || cargo install cargo-ndk

# Android SDK/NDK Setup
if [ ! -d "$ANDROID_HOME/ndk/$NDK_VERSION" ] || [ ! -x "$ANDROID_HOME/platform-tools/adb" ]; then
    echo "Setting up Android SDK in $ANDROID_HOME..."
    if [ ! -d "$ANDROID_HOME/cmdline-tools/latest" ]; then
        mkdir -p "$ANDROID_HOME/cmdline-tools"
        wget https://dl.google.com/android/repository/commandlinetools-linux-11076708_latest.zip -O /tmp/tools.zip
        unzip -q /tmp/tools.zip -d "$ANDROID_HOME/cmdline-tools"
        mv "$ANDROID_HOME/cmdline-tools/cmdline-tools" "$ANDROID_HOME/cmdline-tools/latest"
        rm /tmp/tools.zip
    fi
    export PATH="$PATH:$ANDROID_HOME/cmdline-tools/latest/bin"
    yes | sdkmanager --licenses --sdk_root="$ANDROID_HOME"
    sdkmanager --sdk_root="$ANDROID_HOME" "platform-tools" "platforms;android-34" "platforms;android-30" "ndk;$NDK_VERSION" "build-tools;34.0.0"
fi

# Your own debug keystore for APK signing (the one Gradle debug-signs with)
if [ ! -f "$KEYSTORE" ] && have keytool; then
    echo "Generating debug keystore at $KEYSTORE..."
    mkdir -p "$(dirname "$KEYSTORE")"
    keytool -genkey -v -keystore "$KEYSTORE" -storepass android -alias androiddebugkey \
        -keypass android -keyalg RSA -keysize 2048 -validity 10000 -dname "CN=Android Debug,O=Android,C=US"
fi

# Add to .bashrc if not present
if ! grep -q "ANDROID_HOME" ~/.bashrc; then
    echo "Adding Android environment variables to .bashrc..."
    echo "export ANDROID_HOME=$ANDROID_HOME" >> ~/.bashrc
    echo "export ANDROID_NDK_HOME=$ANDROID_HOME/ndk/$NDK_VERSION" >> ~/.bashrc
    echo "export PATH=\$PATH:\$ANDROID_HOME/platform-tools:\$ANDROID_HOME/cmdline-tools/latest/bin" >> ~/.bashrc
fi

echo ""
echo "=== Re-checking ==="
exec "$0" --check
