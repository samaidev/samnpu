#!/usr/bin/env sh
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
SYS=${ANDROID_SYSROOT:-/opt/android-sysroot/data/data/com.termux/files/usr}
SRC=${1:-$ROOT/src/samnpu_v16_lal_jepa_gpu_fp16.c}
OUT=${2:-$ROOT/build/samnpu_cl_v16_lal_jepa_fp16}
OBJ=/tmp/$(basename "$OUT").o
mkdir -p "$(dirname "$OUT")"
clang-17 --target=aarch64-linux-android34 --sysroot="$SYS" -O3 -fPIE -std=c11 \
  -I"$ROOT/include" -I"$SYS/include" -I"$SYS/include/aarch64-linux-android" \
  -c "$SRC" -o "$OBJ"
ld.lld -pie -dynamic-linker /system/bin/linker64 -L"$SYS/lib" \
  -o "$OUT" "$SYS/lib/crtbegin_dynamic.o" "$OBJ" -lc -lm -ldl "$SYS/lib/crtend_android.o"
rm -f "$OBJ"
ls -lh "$OUT"
