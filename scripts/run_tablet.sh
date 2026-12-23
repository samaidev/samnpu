#!/usr/bin/env bash
set -euo pipefail
ADB_TARGET="${ADB_TARGET:-192.168.0.24:36799}"
DEST="/data/local/tmp/samnpu"
BIN="build/samnpu_cl_v16_lal_jepa_fp16"
adb connect "$ADB_TARGET"
adb -s "$ADB_TARGET" shell "mkdir -p $DEST"
adb -s "$ADB_TARGET" push "$BIN" "$DEST/samnpu_cl_v16_lal_jepa_fp16"
adb -s "$ADB_TARGET" shell "chmod +x $DEST/samnpu_cl_v16_lal_jepa_fp16 && LD_LIBRARY_PATH=/vendor/lib64:/system/lib64 $DEST/samnpu_cl_v16_lal_jepa_fp16 $*"
