#!/usr/bin/env bash
set -euo pipefail
SYSROOT="${ANDROID_SYSROOT:-/opt/android-sysroot/data/data/com.termux/files/usr}"
OUT="build/samnpu_cl_v7_100m_b8"
mkdir -p build
clang-17 --target=aarch64-linux-android34 --sysroot="$SYSROOT" -fuse-ld=lld -O3 -std=c11 -Iinclude -I"$SYSROOT/include" -I"$SYSROOT/include/aarch64-linux-android" -c src/samnpu_v7_100m_b8.c -o build/samnpu_v7_100m_b8.o
ld.lld -pie -dynamic-linker /system/bin/linker64 "$SYSROOT/lib/crtbegin_dynamic.o" build/samnpu_v7_100m_b8.o -L"$SYSROOT/lib" -ldl -lm -lc "$SYSROOT/lib/crtend_android.o" -o "$OUT"
rm -f build/samnpu_v7_100m_b8.o
echo "Built $OUT"
