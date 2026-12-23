#!/usr/bin/env sh
# SamDocker tablets: /vendor is NOT bound into the proot guest by samcommand.
# v16 rescue kit: 13 Adreno OpenCL vendor libs mirrored under /usr/local/lib/gpu
# (fetched via samcommand /ls+/download from the host; survives app restarts
# because the rootfs is persistent). LD_LIBRARY_PATH makes the dlopen fallback
# candidate "libOpenCL.so" resolve, and the bionic linker falls back to a
# unified namespace (no /linkerconfig/ld.config.txt in the guest), so the
# sphal loads (libCB.so, libllvm-qcom.so compiler chain) also resolve here.
GPU=${GPU_LIB_DIR:-/usr/local/lib/gpu}
if [ ! -e "$GPU/libOpenCL.so" ]; then
  echo "[run_gpu] ERROR: $GPU/libOpenCL.so missing — re-run the rescue fetch"
  exit 1
fi
export LD_LIBRARY_PATH=$GPU${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
exec "$@"
