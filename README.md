# samnpu

Minimal OpenCL C training kernel for the lalmodel LAL-Ponder + JEPA workload on Qualcomm Adreno GPUs (NPU path).

This repository keeps a single trainer: `samnpu_v16_lal_jepa_gpu_fp16` (marathon-stable).
Legacy versions v7-v15 (100M quantization series, v13/v14/v15 lal-JEPA lineage) were removed —
full history stays in git (`git log --oneline -- src/`).

## v16 Marathon-Stable Trainer (lalmodel v33.x stability fixes on the NPU MeZO path)

`src/samnpu_v16_lal_jepa_gpu_fp16.c` ports the lalmodel v33.x marathon fixes (proven on the CUDA path) to the NPU:

- **[v33.5] global cosine horizon**: checkpoints carry the global step; `--sched-steps N` stretches the schedule over the marathon total. v15's run2 root cause: resume restarted the cosine at full LR over converged adapters (CE 10.458→10.483, PR 4.85→4.68).
- **[v33.7a] `--restart-cap f`**: caps resumed LR at f x peak (legacy ckpts).
- **[v33.8] NaN/Inf immunity (MeZO form)**: non-finite `lp/ln/g` skips the apply, restores unperturbed weights, keeps training (v15's clip comparisons silently passed NaN through).
- **[v33.7b] health probe**: per-buffer nan/inf + max|w| scan after resume, on immunity hits, and every `--probe K` steps.
- **fix**: pt arrays held 68 buffers but were sized `NUM_LAYERS*6+7` — the `pb` handle was an out-of-bounds stack write present since v15 (caught by `-Warray-bounds`).

What it trains: lalmodel Sprout-faithful frozen FP16 trunk (V=32768 LALT16 BPE / D=512 / H=2048 / L=10, 112.0 MB) + trainable fp32 adapters (LoRA q/v/o + wpe + Ponder + JEPA = 337,414 params), causal online-softmax attention (T=128 window), tied-wte head, GPU cross-entropy — 100% GPU-resident. Real data via the LALT16 loader (uint16 BPE ids, int64 offsets, `.idx` cache) over `tchbcb/lalmodel-data` (CCI2+CNews, 1.44B tokens). Anti-collapse: LeJEPA SIGReg (Epps-Pulley), centered linear CKA on (pred dz, true dz), pairwise-difference cosine, smooth-L1 norm match, GPU collapse monitors (PR, mcos).

**Marathon verdict (Adreno 735, LALT16 real data, `--sched-steps 700`, run C 300 steps + run D resume 400):**

| Seam gs=299→300 | lr at 299 | lr at 300 | LR jump | Run D CE | Run D PR | Run D mcos |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| v15 run2 (bug) | 0.00613 | **0.01000** | +0.00387 cliff | 10.4582 -> **10.4831** (reversed) | 4.85 -> **4.68** | 0.374 -> **0.386** |
| **v16 run D (fixed)** | 0.00613 | **0.00610** | **-0.00003** | 10.4192 -> **10.4155** | 2.39 -> **3.83** | 0.588 -> **0.444** |

Run D: SIGReg 15.00 -> 10.76; 349.9 tok/s / 119.0 GFLOPS (parity with v15: 352 / 119.8).

## Build

### SamDocker (clang-17 + lld + Android sysroot)

```sh
./scripts/build_samdocker.sh src/samnpu_v16_lal_jepa_gpu_fp16.c build/samnpu_cl_v16_lal_jepa_fp16
```

### Android NDK

```sh
export ANDROID_NDK_HOME=/path/to/android-ndk
./scripts/build_ndk.sh
```

## Run

Inside the SamDocker tablet terminal (no adb — the terminal IS the tablet):

```sh
./scripts/run_gpu.sh ./build/samnpu_cl_v16_lal_jepa_fp16 --steps 300 \
  --sched-steps 700 --data ~/lalmodel/data/cci2_clean.bin16 --save v16_runC.pt
./scripts/run_gpu.sh ./build/samnpu_cl_v16_lal_jepa_fp16 --steps 400 \
  --sched-steps 700 --data ~/lalmodel/data/cci2_clean.bin16 --resume v16_runC.pt
```

Host side via adb (legacy path): `./scripts/run_tablet.sh --steps 300 --sched-steps 700 --data cci2_clean.bin16`.

### GPU rescue (proot guests without /vendor)

SamDocker's proot guest cannot see `/vendor` (samcommand binds /system, /apex but not /vendor), so
`libOpenCL.so` vanishes after app restarts. `scripts/run_gpu.sh` + `docs/GPU-RESCUE.md` document the
persistent fix: mirror the 13-lib Adreno OpenCL closure (incl. the `libllvm-qcom.so` kernel compiler)
into `/usr/local/lib/gpu` via samcommand's host-side `/ls` + `/download` + `/upload`, then run under
`LD_LIBRARY_PATH` — verified at 346-350 tok/s / 117.7-119.0 GFLOPS on Adreno 735, parity with the
pre-restart /vendor path.

## License

MIT License - Copyright (c) 2026 samaidev
