#!/bin/bash
# Downloads LiteRT's C library (libLiteRt.dll / .so / .dylib) for the
# hexagon model build (tools/tflite-io's equalize and hexagon-quantize run
# the float model on it). It comes from Google's ai-edge-litert 2.3.0 wheel
# on PyPI (Apache-2.0), the version the shipped model was built with: a
# wheel is a zip file, so no Python is involved. SHA-256 checked.
#
# usage: tools/hexagon/fetch_litert.sh [dest dir]   (default: target/litert)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DEST="${1:-$ROOT/target/litert}"
PYPI=https://files.pythonhosted.org/packages
case "$(uname -s)-$(uname -m)" in
    MINGW*|MSYS*|CYGWIN*)
        URL=$PYPI/e6/f6/3815cac6024136a6aa00b52957367661ecbaa9539d15348f4394cfb5db5d/ai_edge_litert-2.3.0-cp310-cp310-win_amd64.whl
        SUM=2b9c0a189250c5f9296de08f6fd0ba85cbd3b95f80219a433096abb0a433967e
        LIB=libLiteRt.dll ;;
    Linux-x86_64)
        URL=$PYPI/50/8f/185ceea9c2634f5ba64244b33bbb210df6813ab2ed07558f63b4ad22f445/ai_edge_litert-2.3.0-cp310-cp310-manylinux_2_27_x86_64.whl
        SUM=e104683ee0dead1243002a218637cc435c36fdb01103799335027252314e727b
        LIB=libLiteRt.so ;;
    Darwin-arm64)
        URL=$PYPI/98/3c/cabb25a96e037f28fc4686eb10fc0b66d7a6ca6a1d94990194eed8480d02/ai_edge_litert-2.3.0-cp310-cp310-macosx_12_0_arm64.whl
        SUM=259433a003149edb091f77cbec7948e6d2ddcf9e5b983e97466ca1e87f868909
        LIB=libLiteRt.dylib ;;
    *) echo "no ai-edge-litert wheel for $(uname -s) $(uname -m)"; exit 1 ;;
esac
[ -f "$DEST/$LIB" ] && { echo "$DEST/$LIB"; exit 0; }
mkdir -p "$DEST"
WHL="$DEST/ai_edge_litert.whl"
curl -fsSL -o "$WHL" "$URL"
GOT=$( (sha256sum "$WHL" 2>/dev/null || shasum -a 256 "$WHL") | cut -d' ' -f1)
[ "$GOT" = "$SUM" ] || { echo "$WHL: SHA-256 $GOT, expected $SUM"; rm -f "$WHL"; exit 1; }
unzip -o -j -q "$WHL" "ai_edge_litert/$LIB" -d "$DEST"
rm -f "$WHL"
echo "$DEST/$LIB"
