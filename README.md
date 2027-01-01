# High-Performance CUDA Matrix Multiplication & Reduction Kernels

A low-level GPU computing repository implementing and benchmarking custom CUDA kernels from naive baselines to hardware-optimized versions on NVIDIA Ada Lovelace (`sm_89`). Designed to demonstrate memory hierarchy optimization, warp-level primitives, bank conflict elimination, and roofline-driven profiling.

## Key Highlights & Results

* **Optimization 1 (2D Shared Memory Tiling):** Reduced strided global VRAM transactions on `4096 × 4096` FP32 matrices (192 MB working set exceeding the 48 MB L2 cache), achieving a **1.30x speedup** (`62.704 ms` → `48.160 ms`, **2,853.8 GFLOP/s**) over the naive global-memory baseline.
* **Optimization 2 (`+1` Shared Memory Bank Padding):** Eliminated 32-way shared memory bank conflicts on `4096 × 4096` matrix transpose (`tile[TILE][TILE + 1]`), cutting execution time from `0.391 ms` to **`0.370 ms` (1.06x speedup)** and achieving **362.8 GB/s (72.0% of peak hardware bandwidth)**.
* **Optimization 3 (Hybrid Block + Warp Shuffle Reductions):** Replaced multi-barrier shared tree reductions (`fast_sum.cu`) with register-level `__shfl_down_sync` primitives (`warp_sum.cu` & `hybrid_sum.cu`), collapsing 128-thread blocks using a 4-element shared array and a single `__syncthreads()` barrier.

## Performance Benchmarks

Tested on **NVIDIA GeForce RTX 4070 Ti (60 SMs, 48 MB L2 Cache, 504 GB/s Peak Bandwidth)** | **CUDA Toolkit (`nvcc` `-arch=sm_89`)** | **Input Size: `4096 × 4096` FP32 (`2 * N³ = 137.44 GFLOPs`)**

*(Note: Rows marked `[Projected]` indicate theoretical target ranges prior to Nsight Compute profiling.)*

| Kernel Version | Execution Time (ms) | Effective Bandwidth (GB/s) | Throughput (GFLOP/s) | Speedup vs. Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **v1: Naive Global Memory (`matmul_race.cu`)** | `62.704 ms` | — (L2/VRAM bound) | `2,191.9` | `1.00x` |
| **v2: Shared Memory Tiled `32×32` (`matmul_race.cu`)** | **`48.160 ms`** | — (16×/32× fewer VRAM reads) | **`2,853.8`** | **`1.30x`** |
| **v3: 2D Transpose + Bank Padding (`transpose_race.cu`)** | **`0.370 ms`** (vs. `0.391 ms`) | **`362.8 GB/s`** (72.0% peak) | — (Memory-bound) | **`1.06x`** (vs. unpadded) |
| **v4: Bandwidth-Saturated Vector Op (`occupancy_test.cu`)** | **`0.949 ms`** (50M floats) | **`421.5 GB/s`** (83.6% peak) | — (Memory-bound) | — (50% vs. 100% occ. tie) |
| **v5: Register-Tiled / Coarsened MatMul `[Projected]`** | `~12.0 – 18.0 ms` | — | `~7,600 – 11,450` | `~3.5x – 5.2x` |
| **v6: Vectorized (`float4`) + Unrolled `[Projected]`** | `~8.0 – 11.0 ms` | `~450 – 475 GB/s` | `~12,500 – 17,100` | `~5.7x – 7.8x` |

## Repository Structure

```text
C:\Projects\CUDA\
├── hello.cu / global_id.cu         # 1D grid/block indexing & 32-thread warp scheduling tests
├── Doubler.cu / vector_add.cu      # Host-device memory pipeline & ceiling-division grid sizing
├── relu.cu / guardrail.cu          # Element-wise FP32 activation & out-of-bounds thread guards
├── matrix_boost.cu                 # 2D dim3 grid indexing & row-major memory flattening
├── atomic_sum.cu / dot_product.cu  # Thread-safe global reductions using hardware atomicAdd
├── shared_reverse.cu / fast_sum.cu # __shared__ memory SRAM caching & tree stride reductions
├── warp_sum.cu / hybrid_sum.cu     # __shfl_down_sync register shuffles & __device__ helpers
├── device_specs.cu / block_limit.cu# cudaDeviceProp inspection & 1,024 threads/block limit check
├── timer_test.cu / mem_race.cu     # cudaEvent_t benchmarking & L2 cache vs. shared memory race
├── matmul_race.cu                  # 4096x4096 Naive vs. 32x32 Tiled Shared Memory MatMul
├── transpose_race.cu               # 4096x4096 Matrix Transpose with +1 bank conflict padding
├── occupancy_test.cu               # Block size (32/128/256/1024) DRAM saturation benchmark
└── README.md                       # Documentation, benchmarks & optimization roadmap
