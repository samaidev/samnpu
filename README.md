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
