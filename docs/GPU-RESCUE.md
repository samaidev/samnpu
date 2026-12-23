# GPU Rescue: Adreno OpenCL inside the SamDocker proot guest

## Symptom

`OpenCL load failed` from any samnpu binary although the tablet has an
Adreno GPU. Cause: samcommand launches every /exec inside proot with
`-b /system:/system -b /apex:/apex` etc. but **no /vendor bind** — and
Qualcomm keeps libOpenCL in /vendor/lib64. After a SamDocker/app restart
that re-launches samcommand the guest can no longer reach it. (mount,
/proc/*/root and symlink escapes are all blocked: proot fakes root.)

## Fix (persistent, ~36 MB once)

samcommand serves /ls, /stat, /download, /upload on the HOST side, outside
proot — use them to mirror the vendor OpenCL closure into the guest rootfs:

1. `GET /ls?path=/vendor/lib64` (host view)
2. `GET /download?path=/vendor/lib64/<lib>` each
3. `POST /upload?path=/data/user/0/com.samaidev.samdocker/files/rootfs/usr/local/lib/gpu/<lib>`
   (chunked, <=512KB per request — tunnel nginx caps bodies at 1 MB)

Closure (13 libs): libOpenCL.so (stub), libOpenCL_adreno.so (impl),
libCB.so (driver userland), libgsl.so, libadreno_utils.so,
libkernelmanager.so, **libllvm-qcom.so** (the OpenCL kernel compiler — without
it clBuildProgram fails with an EMPTY build log), libq3dtools_adreno.so,
libgralloc.qti.so, vendor.qti.hardware.display.mapper@{3.0,4.0}.so,
mapperextensions@{1.0,1.1}.so. All other NEEDED libs are already visible
under guest /system/lib64 + /apex (bionic, libc++, libcutils, libvndksupport,
libhidlbase, android.hardware.graphics.mapper/allocator stubs, ...).

Why it works with only LD_LIBRARY_PATH: the guest has no
/linkerconfig/ld.config.txt, so the bionic linker falls back to the unified
(un-fenced) namespace; libvndksupport's sphal loader then degrades to plain
dlopen and LD_LIBRARY_PATH resolves everything.

## Use

```sh
./scripts/run_gpu.sh ./build/samnpu_cl_v16_lal_jepa_fp16 --steps 300 \
    --data ~/lalmodel/data/cci2_clean.bin16 --save v16_run1.pt
```

run_gpu.sh exports LD_LIBRARY_PATH=/usr/local/lib/gpu (override with
GPU_LIB_DIR). The rootfs persists across app restarts, so the mirror only
needs to be fetched once per device image.

## Verified

2026-12-23: Adreno 735, samnpu_cl_v16, LALT16 195310-sample corpus,
346 tok/s fwd / 117.7 GFLOPS — parity with the pre-restart /vendor path
(355 tok/s / 120.8 GFLOPS).
