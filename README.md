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
