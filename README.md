# samnpu

Minimal OpenCL C training/inference kernel for 100M-parameter transformer workloads on Qualcomm Adreno 735 GPUs.

This repository keeps the optimal version: `samnpu_cl_v7_100m_b8`.

## Adreno 735 Benchmark Comparison

| Version | Throughput | Step Time | Compute | Loss |
| --- | --- | --- | --- | --- |
| v5_100m | 96.5 tok/s | 165.7 ms/step | - | - |
| v6_100m_batched | 57.7 tok/s | 554.7 ms/step | 10.2 GFLOPS | - |
| **v7_100m_b8** | **145.3 tok/s** | **110.1 ms/step** | **25.8 GFLOPS** | **6.0501 -> 5.8119** |

## Key Findings

- **Row-major `half4 + convert_float4 + dot4`** reaches **43.2 GFLOPS** on Adreno 735.
- Native **`half4 fma`** degrades sharply to **5.0 GFLOPS**.

## Build

### SamDocker (clang-17 + lld + Android sysroot)

```bash
./scripts/build_samdocker.sh
```

Outputs `build/samnpu_cl_v7_100m_b8`.

### Android NDK

```bash
export ANDROID_NDK_HOME=/path/to/android-ndk
./scripts/build_ndk.sh
```

## Run on Tablet

```bash
ADB_TARGET=192.168.0.24:36799 ./scripts/run_tablet.sh
```

## License

MIT License - Copyright (c) 2026 samaidev

## v9 Benchmark (Adreno 735, 106.56M, `steps=16`)

`src/samnpu_v9_100m.c` adds unified `--bits 4|2` and `--1sided` MeZO support.

| Mode | Base Weights | fwd (B=8) | Step Time | fwd tok/s | uniq tok/s | GFLOPS | Loss |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| INT4 2sided | 50.81 MB | 28.8 ms | 77.8 ms | 205.8 | 102.9 | 36.5 | 6.0012 -> 5.1596 |
| INT4 1sided | 50.81 MB | 28.2 ms | 44.4 ms | 180.2 | 180.2 | 32.0 | 6.0012 -> 5.6368 |
| INT2 2sided | 25.41 MB | 18.3 ms | 47.1 ms | 339.6 | 169.8 | 60.2 | 5.9070 -> 5.5226 |
| INT2 1sided | 25.41 MB | 18.0 ms | 27.0 ms | 296.6 | 296.6 | 52.6 | 5.9070 -> 5.7367 |

Build in SamDocker (Alpine clang-17 + ld.lld, PIE required on Android 17):
```sh
./scripts/build_samdocker.sh src/samnpu_v9_100m.c build/samnpu_cl_v9_100m
```

## v10 Lossless FP16 Benchmark (Adreno 735, 106.56M, `steps=16`)

`src/samnpu_v10_100m_fp16.c` delivers pure hardware/algorithmic speedups with **zero quantization** (203.25 MB FP16):
- `cl_khr_subgroups` (`hw_sg_size=128`) coalesced K-reduction
- `img_sg_4r_t4`: 4 rows x 4 tokens = 16 FP32 accumulators/thread (Adreno 735 register sweet spot; micro-bench peaks at **93.7 GFLOPS** at `B=32`, **87.7 GFLOPS** at `B=8`)
- `image2d_t` (`CL_RGBA`, `CL_HALF_FLOAT`) + `read_imagef` TP/L1 texture cache
- `CL_PERF_HINT_HIGH_QCOM` + `CL_PRIORITY_HINT_HIGH_QCOM`

| Version / Mode | Base Weights | fwd (B=8) | Step Time | fwd tok/s | uniq tok/s | GFLOPS | Loss |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| v7 FP16 B=8 | 203.25 MB FP16 | 53.1 ms | 110.1 ms | 145.3 | — | 25.8 | 6.0501 -> 5.8119 |
| v9 INT4 2sided | 50.81 MB INT4 | 28.8 ms | 77.8 ms | 205.8 | 102.9 | 36.5 | 6.0012 -> 5.1596 |
| v9 INT2 1sided | 25.41 MB INT2 | 18.0 ms | 27.0 ms | 296.6 | 296.6 | 52.6 | 5.9070 -> 5.7367 |
| **v10 FP16 2sided** | **203.25 MB FP16** | **22.8 ms** | **49.5 ms** | **323.2** | **161.6** | **57.3** | 5.6836 -> 5.5400 |
| **v10 FP16 1sided** | **203.25 MB FP16** | **23.0 ms** | **25.3 ms** | **316.4** | **316.4** | **56.1** | 5.6836 -> 5.6565 |

Build in SamDocker (PIE required on Android 17):
```sh
./scripts/build_samdocker.sh src/samnpu_v10_100m_fp16.c build/samnpu_cl_v10_100m_fp16
```

## v14 lal-JEPA Micro-Demo (Adreno 735)

`src/samnpu_v14_lal_jepa_gpu_fp16.c` moves LAL-Ponder, the JEPA future predictor and LeJEPA SIGReg (Epps-Pulley) entirely onto OpenCL GPU kernels:

- **100% GPU-resident, zero-roundtrip lossless FP16**: eliminates v13's +7.5 ms host h0 readback / CPU loops / y_mix writeback
- All parameters (LoRA + Ponder + JEPA) perturbed on-GPU by the exact same MeZO seed
- Zero ternary quantization, zero EMA teacher, zero stop-grad hacks (toy vocab 256, micro-demo scale)

## v15 Real lalmodel Trainer (Adreno 735, lalmodel Sprout trunk, real LALT16 data, `steps=300+400`)

`src/samnpu_v15_lal_jepa_gpu_fp16.c` turns the v14 micro-demo into a real lalmodel trainer on the NPU:

- **lalmodel Sprout-faithful trunk**: V=32768 (LALT16 BPE) / D=512 / H=2048 / L=10, frozen FP16
  (112.0 MB) + trainable fp32 adapters (LoRA q/v/o + wpe + Ponder + JEPA = 337,414 params),
  **causal online-softmax attention** (GPU kernel, T=128 window), tied-wte head, GPU
  cross-entropy — 100% GPU-resident, only ~1.5 KB of scalar readbacks per forward.
- **Real data**: LALT16 loader (uint16 BPE ids, int64 offsets, `.idx` cache) over
  `tchbcb/lalmodel-data` (CCI2+CNews, 1.44B tokens); W=8 windows x T=128 tokens per forward,
  prediction rows every 32 tokens.
- **Anti-collapse upgrade** (from `galilai-group/lejepa` + `vanwayplus/open_solved_jepa`):
  faithful LeJEPA SIGReg (Epps-Pulley, t∈[0,3], 17 knots, symmetric 2dt/dt weights, xN,
  M=256 fresh unit projections per step), centered linear CKA on (pred dz, true dz),
  pairwise-difference cosine, smooth-L1 norm match, and GPU collapse monitors
  (participation ratio PR = tr(G)^2/||G||_F^2, mean off-diagonal cosine).
- **MeZO 2-sided SPSA** (v14 recipe: eps=1e-3, clip=2, cosine LR) with per-step checkpoint
  save/resume (`--save`/`--resume`/`--save-every`).

Run (host side via adb, Adreno 735, 8 windows x 128 tokens = 1024 tok/fwd):

| Run | Steps | CE | SIGReg | PR | mcos | tok/s | GFLOPS |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| run1 | 300 | 10.4655 -> 10.4101 | 8.01 -> 6.46 | 5.57 -> 6.25 | 0.330 -> 0.294 | 355 | 120.8 |
| run2 (resume) | 400 | 10.4582 -> 10.4831 | 8.58 -> 9.01 | 4.85 -> 4.68 | 0.374 -> 0.386 | 352 | 119.8 |

Init CE = 10.47 ~= ln(32768) as expected for the random frozen trunk; LoRA-only MeZO descends
slowly — the trunk stays frozen by design (FP16 images are immutable on GPU), so v15 is an
adapter trainer / anti-collapse testbed, not a from-scratch pretrainer.

Build & run (host side via adb):
```sh
./scripts/build_samdocker.sh src/samnpu_v15_lal_jepa_gpu_fp16.c build/samnpu_cl_v15_lal_jepa_fp16
adb push build/samnpu_cl_v15_lal_jepa_fp16 /data/local/tmp/samnpu/
adb shell "cd /data/local/tmp/samnpu && LD_LIBRARY_PATH=/vendor/lib64:/system/lib64 \
  ./samnpu_cl_v15_lal_jepa_fp16 --steps 300 --data cci2_clean.bin16 --save v15_run1.pt"
```

## v16 Marathon-Stable Trainer (lalmodel v33.x stability fixes on the NPU MeZO path)

`src/samnpu_v16_lal_jepa_gpu_fp16.c` ports the lalmodel v33.x marathon fixes (proven on the CUDA path) to the NPU:

- **[v33.5] global cosine horizon**: checkpoints carry the global step; `--sched-steps N` stretches the schedule over the marathon total. v15's run2 root cause: resume restarted the cosine at full LR over converged adapters (CE 10.458→10.483, PR 4.85→4.68).
- **[v33.7a] `--restart-cap f`**: caps resumed LR at f x peak (legacy ckpts).
- **[v33.8] NaN/Inf immunity (MeZO form)**: non-finite `lp/ln/g` skips the apply, restores unperturbed weights, keeps training (v15's clip comparisons silently passed NaN through).
- **[v33.7b] health probe**: per-buffer nan/inf + max|w| scan after resume, on immunity hits, and every `--probe K` steps.
- **fix**: pt arrays held 68 buffers but were sized `NUM_LAYERS*6+7` — the `pb` handle was an out-of-bounds stack write present since v15 (caught by `-Warray-bounds`).

**Marathon verdict (Adreno 735, LALT16 real data, `--sched-steps 700`, run C 300 steps + run D resume 400):**

| Seam gs=299→300 | lr at 299 | lr at 300 | LR jump | Run D CE | Run D PR | Run D mcos |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| v15 run2 (bug) | 0.00613 | **0.01000** | +0.00387 cliff | 10.4582 -> **10.4831** (reversed) | 4.85 -> **4.68** | 0.374 -> **0.386** |
| **v16 run D (fixed)** | 0.00613 | **0.00610** | **-0.00003** | 10.4192 -> **10.4155** | 2.39 -> **3.83** | 0.588 -> **0.444** |

Run D: SIGReg 15.00 -> 10.76; 349.9 tok/s / 119.0 GFLOPS (parity with v15: 352 / 119.8).

Build & run inside the SamDocker tablet (no adb — the terminal IS the tablet):

```sh
./scripts/build_samdocker.sh src/samnpu_v16_lal_jepa_gpu_fp16.c build/samnpu_cl_v16_lal_jepa_fp16
./scripts/run_gpu.sh ./build/samnpu_cl_v16_lal_jepa_fp16 --steps 300 \
  --sched-steps 700 --data ~/lalmodel/data/cci2_clean.bin16 --save v16_runC.pt
./scripts/run_gpu.sh ./build/samnpu_cl_v16_lal_jepa_fp16 --steps 400 \
  --sched-steps 700 --data ~/lalmodel/data/cci2_clean.bin16 --resume v16_runC.pt
```

### GPU rescue (proot guests without /vendor)

SamDocker's proot guest cannot see `/vendor` (samcommand binds /system, /apex but not /vendor), so
`libOpenCL.so` vanishes after app restarts. `scripts/run_gpu.sh` + `docs/GPU-RESCUE.md` document the
persistent fix: mirror the 13-lib Adreno OpenCL closure (incl. the `libllvm-qcom.so` kernel compiler)
into `/usr/local/lib/gpu` via samcommand's host-side `/ls` + `/download` + `/upload`, then run under
`LD_LIBRARY_PATH` — verified at 346-350 tok/s / 117.7-119.0 GFLOPS on Adreno 735, parity with the
pre-restart /vendor path.
