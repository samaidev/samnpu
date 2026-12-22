#!/usr/bin/env bash
set -euo pipefail
NDK="${ANDROID_NDK_HOME:-${ANDROID_NDK_ROOT:-}}"
if [[ -z "$NDK" ]]; then
  echo "Please set ANDROID_NDK_HOME or ANDROID_NDK_ROOT" >&2
  exit 1
fi
API="${ANDROID_API:-34}"
HOST_TAG="$(uname -s | tr A-Z a-z)-x86_64"
CC="${NDK}/toolchains/llvm/prebuilt/${HOST_TAG}/bin/aarch64-linux-android${API}-clang"
OUT="build/samnpu_cl_v7_100m_b8"
mkdir -p build
"$CC" -O3 -std=c11 -Iinclude src/samnpu_v7_100m_b8.c -ldl -lm -o "$OUT"
echo "Built $OUT"
