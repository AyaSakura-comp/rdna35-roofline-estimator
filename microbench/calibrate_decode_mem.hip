// RDNA 3.5 (gfx1151 / Radeon 8060S Strix Halo) Decode Memory-Subsystem,
// Bank/Channel Interleaving, MALL Retention, DMA/UMA, and
// Memory-Bound-During-Compute Overlap Calibration Suite.
//
// Compile:
//   hipcc -O3 --offload-arch=gfx1151 --rocm-path=/opt/rocm-7.14.0 \
//     -isystem /opt/rocm-7.14.0/include calibrate_decode_mem.hip -o calibrate_decode_mem

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cmath>
#include <numeric>

#define HIP_CHECK(cmd) do { \
    hipError_t _hip_err = (cmd); \
    if (_hip_err != hipSuccess) { \
        fprintf(stderr, "HIP error %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(_hip_err)); \
        exit(1); \
    } \
} while (0)

typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t u32x2 __attribute__((ext_vector_type(2)));

template <bool NT>
__device__ __forceinline__ u32x4 load_b128(const u32x4* p) {
    if constexpr (NT) {
        return __builtin_nontemporal_load(p);
    } else {
        return *p;
    }
}

template <bool NT>
__device__ __forceinline__ u32x2 load_b64(const u32x2* p) {
    if constexpr (NT) {
        return __builtin_nontemporal_load(p);
    } else {
        return *p;
    }
}

template <bool NT>
__device__ __forceinline__ uint32_t load_b32(const uint32_t* p) {
    if constexpr (NT) {
        return __builtin_nontemporal_load(p);
    } else {
        return *p;
    }
}

template <bool NT>
__device__ __forceinline__ void store_b128(u32x4* p, u32x4 v) {
    if constexpr (NT) {
        __builtin_nontemporal_store(v, p);
    } else {
        *p = v;
    }
}

// =============================================================================
// 1. Pointer-Chase Latency across Memory Hierarchy (L0 -> L1 -> L2 -> MALL -> DRAM -> TLB)
// =============================================================================
__global__ void k_pchase(const uint32_t* __restrict__ next, uint32_t* __restrict__ out, int steps) {
    uint32_t idx = 0;
    for (int i = 0; i < steps; ++i) {
        idx = next[idx];
    }
    if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = idx;
}

// =============================================================================
// 2. MLP & Load-Width Saturation Sweep (Grid x Block x Unroll x Width x NT)
// =============================================================================
template <int UNROLL, bool NT>
__global__ void k_stream_b128(const u32x4* __restrict__ src, uint32_t* __restrict__ out, size_t n_vec) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint32_t acc = 0;
    size_t step = stride * UNROLL;
    for (size_t base = tid; base + (UNROLL - 1) * stride < n_vec; base += step) {
        u32x4 v[UNROLL];
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            v[u] = load_b128<NT>(src + base + (size_t)u * stride);
        }
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            acc ^= v[u][0] ^ v[u][1] ^ v[u][2] ^ v[u][3];
        }
    }
    if (tid == 0) out[0] = acc;
}

template <bool NT>
__global__ void k_stream_b64(const u32x2* __restrict__ src, uint32_t* __restrict__ out, size_t n_vec) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint32_t acc = 0;
    for (size_t i = tid; i + stride < n_vec; i += stride * 2) {
        u32x2 v0 = load_b64<NT>(src + i);
        u32x2 v1 = load_b64<NT>(src + i + stride);
        acc ^= v0[0] ^ v0[1] ^ v1[0] ^ v1[1];
    }
    if (tid == 0) out[0] = acc;
}

template <bool NT>
__global__ void k_stream_b32(const uint32_t* __restrict__ src, uint32_t* __restrict__ out, size_t n_vec) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint32_t acc = 0;
    for (size_t i = tid; i + 3 * stride < n_vec; i += stride * 4) {
        uint32_t v0 = load_b32<NT>(src + i);
        uint32_t v1 = load_b32<NT>(src + i + stride);
        uint32_t v2 = load_b32<NT>(src + i + 2 * stride);
        uint32_t v3 = load_b32<NT>(src + i + 3 * stride);
        acc ^= v0 ^ v1 ^ v2 ^ v3;
    }
    if (tid == 0) out[0] = acc;
}

// =============================================================================
// 3. DRAM Channel / Bank Interleaving & Row-Buffer Probes
// =============================================================================
// 3a. Multi-WG Power-of-2 Stride Aliasing:
//     Every WG starts at `blockIdx.x * wg_stride_vec` and reads `vecs_per_wg` contiguous b128s,
//     stepping forward by `gridDim.x * wg_stride_vec` (or wrapping inside 256 MiB).
//     If wg_stride aliases to the same UMC channels / DRAM banks, all 20 WGPs collide!
__global__ void k_wg_channel_alias(
    const u32x4* __restrict__ src,
    uint32_t* __restrict__ out,
    size_t mask_vec,
    size_t wg_stride_vec,
    int iters_per_wg)
{
    uint32_t acc = 0;
    size_t base = ((size_t)blockIdx.x * wg_stride_vec) & mask_vec;
    // Each iter reads 16 * 256 threads * 16 B = 64 KiB? No, keep per-iter = blockDim.x * 16 B = 4 KiB
    // Step by wg_stride_vec * gridDim.x? No: step within each WG by 256 threads (4 KiB), or by wg_stride.
    // To keep ALL WGs synchronized on the SAME channel/bank modulus every iteration,
    // advance every WG by `step_vec` (aligned to channel period, e.g., 16 MiB / iters or simple fixed stride).
    size_t lane = threadIdx.x;
    for (int it = 0; it < iters_per_wg; ++it) {
        // Read 1 b128 per thread at offset `base + lane`, then jump by `wg_stride_vec * 32`
        size_t idx0 = (base + (size_t)it * 256 + lane) & mask_vec;
        u32x4 v = __builtin_nontemporal_load(src + idx0);
        acc ^= v[0] ^ v[1] ^ v[2] ^ v[3];
    }
    if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = acc;
}

// 3b. Exact Per-Thread Stride Sweep (exposes cache line, channel interleave, row buffer)
__global__ void k_elem_stride(
    const u32x4* __restrict__ src,
    uint32_t* __restrict__ out,
    size_t mask_vec,
    size_t stride_vec,
    int iters)
{
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t nthreads = (size_t)gridDim.x * blockDim.x;
    uint32_t acc = 0;
    for (int it = 0; it < iters; ++it) {
        size_t idx = ((tid + (size_t)it * nthreads) * stride_vec) & mask_vec;
        u32x4 v = __builtin_nontemporal_load(src + idx);
        acc ^= v[0] ^ v[1] ^ v[2] ^ v[3];
    }
    if (tid == 0) out[0] = acc;
}

// 3c. Random-Row Burst-Length Sweep (simulates MoE expert row fetch of BURST_BYTES each!)
//     Each wave fetches BURST_BYTES contiguously from a pseudo-random address in 256 MiB.
template <int BURST_B128_PER_WAVE>
__global__ void k_random_row_burst(
    const u32x4* __restrict__ src,
    uint32_t* __restrict__ out,
    size_t mask_vec,
    int n_bursts_per_wave)
{
    uint32_t wave_id = ((uint32_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31;
    uint32_t acc = 0;
    // SplitMix32 hash for uncorrelated random row addresses across 256 MiB
    uint32_t state = wave_id * 0x9e3779b9u + 0x85ebca6bu;
    for (int b = 0; b < n_bursts_per_wave; ++b) {
        state += 0x9e3779b9u;
        uint32_t z = state;
        z = (z ^ (z >> 16)) * 0x7feb352du;
        z = (z ^ (z >> 15)) * 0x846ca68bu;
        z = z ^ (z >> 16);
        // Align start to BURST_B128_PER_WAVE * 32? Align to 4-vec (64B) cache line
        size_t base = ((size_t)z << 2) & mask_vec;
        #pragma unroll
        for (int k = 0; k < BURST_B128_PER_WAVE; ++k) {
            size_t idx = (base + (size_t)k * 32 + lane) & mask_vec;
            u32x4 v = __builtin_nontemporal_load(src + idx);
            acc ^= v[0] ^ v[1] ^ v[2] ^ v[3];
        }
    }
    if (wave_id == 0 && lane == 0) out[0] = acc;
}

// =============================================================================
// 4. Read / Write / Turnaround & MALL Residency Protection Test
// =============================================================================
template <bool NT_RD, bool NT_WR>
__global__ void k_write_b128(u32x4* __restrict__ dst, size_t n_vec) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    u32x4 v = {(uint32_t)tid, (uint32_t)tid + 1, (uint32_t)tid + 2, (uint32_t)tid + 3};
    for (size_t i = tid; i < n_vec; i += stride) {
        store_b128<NT_WR>(dst + i, v);
    }
}

template <bool NT_RD, bool NT_WR, int RD_PER_WR>
__global__ void k_rw_ratio(const u32x4* __restrict__ src, u32x4* __restrict__ dst, size_t n_vec_rd) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t base = tid; base + (RD_PER_WR - 1) * stride < n_vec_rd; base += stride * RD_PER_WR) {
        u32x4 acc = {0, 0, 0, 0};
        #pragma unroll
        for (int r = 0; r < RD_PER_WR; ++r) {
            u32x4 v = load_b128<NT_RD>(src + base + (size_t)r * stride);
            acc[0] ^= v[0]; acc[1] ^= v[1]; acc[2] ^= v[2]; acc[3] ^= v[3];
        }
        store_b128<NT_WR>(dst + (base / RD_PER_WR), acc);
    }
}

// Read hot buffer (e.g. 16 MiB GDN state) once with default cacheable loads to test if it's in MALL!
__global__ void k_read_hot(const u32x4* __restrict__ hot, uint32_t* __restrict__ out, size_t n_vec, int reps) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint32_t acc = 0;
    for (int r = 0; r < reps; ++r) {
        for (size_t i = tid; i + stride < n_vec; i += stride * 2) {
            u32x4 v0 = hot[i];
            u32x4 v1 = hot[i + stride];
            acc ^= v0[0] ^ v0[1] ^ v0[2] ^ v0[3] ^ v1[0] ^ v1[1] ^ v1[2] ^ v1[3];
        }
    }
    if (tid == 0) out[0] = acc;
}

// =============================================================================
// 5. Memory-Bound-During-Compute Roofline (DRAM b128 + VALU/Dequant Overlap)
// =============================================================================
// Simulates real decode GEMV (MXFP4/Q4/Q8 dequant + FMA) while streaming 256 MiB from DRAM.
// Mode A (SWPIPE=false): load -> immediate dependent VALU (forces s_waitcnt vmcnt(0)!)
// Mode B (SWPIPE=true):  2-stage prefetch -> compute on stage 0 while stage 1 is in flight!
template <int VALU_OPS_PER_B128, bool SWPIPE, bool NT>
__global__ void k_mem_compute_overlap(
    const u32x4* __restrict__ src,
    float* __restrict__ out,
    size_t n_vec)
{
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float x0 = 1.0001f + (threadIdx.x & 31) * 1e-4f;
    float x1 = 0.9997f - (threadIdx.x & 31) * 1e-4f;

    auto do_valu = [&](u32x4 v) {
        float f0 = __uint_as_float((v[0] & 0x007fffffu) | 0x3f800000u);
        float f1 = __uint_as_float((v[1] & 0x007fffffu) | 0x3f800000u);
        float f2 = __uint_as_float((v[2] & 0x007fffffu) | 0x3f800000u);
        float f3 = __uint_as_float((v[3] & 0x007fffffu) | 0x3f800000u);
        // Each iter = 4 FMAs (4 VALU ops). Total = VALU_OPS_PER_B128 ops.
        #pragma unroll
        for (int c = 0; c < VALU_OPS_PER_B128 / 4; ++c) {
            a0 = __fmaf_rn(f0, x0, a0);
            a1 = __fmaf_rn(f1, x1, a1);
            a2 = __fmaf_rn(f2, x0, a2);
            a3 = __fmaf_rn(f3, x1, a3);
            f0 = __fmaf_rn(f0, 0.9999f, 0.0001f);
            f1 = __fmaf_rn(f1, 0.9998f, 0.0002f);
        }
        if constexpr (VALU_OPS_PER_B128 == 0) {
            a0 += f0 + f1 + f2 + f3;
        }
    };

    if constexpr (!SWPIPE) {
        for (size_t i = tid; i < n_vec; i += stride) {
            u32x4 v = load_b128<NT>(src + i);
            do_valu(v);
        }
    } else {
        if (tid < n_vec) {
            u32x4 cur = load_b128<NT>(src + tid);
            for (size_t i = tid + stride; i < n_vec; i += stride) {
                u32x4 nxt = load_b128<NT>(src + i);
                do_valu(cur);
                cur = nxt;
            }
            do_valu(cur);
        }
    }
    if (tid == 0) out[0] = a0 + a1 + a2 + a3;
}

// 5b. Reduction / Barrier Drain Frequency Test (simulates K=256 / K=512 / K=2048 short K-loops!)
template <int LOADS_PER_REDUCE>
__global__ void k_reduce_drain(
    const u32x4* __restrict__ src,
    float* __restrict__ out,
    size_t n_vec)
{
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    float sum = 0.0f;
    int cnt = 0;
    for (size_t i = tid; i < n_vec; i += stride) {
        u32x4 v = __builtin_nontemporal_load(src + i);
        float f = (float)((v[0] ^ v[1] ^ v[2] ^ v[3]) & 255);
        sum += f;
        if (++cnt == LOADS_PER_REDUCE) {
            // Warp butterfly reduction (drains vmcnt!)
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sum += __shfl_xor(sum, off, 32);
            }
            cnt = 0;
        }
    }
    if (tid == 0) out[0] = sum;
}

// 6. Empty kernel for Launch / Graph Overhead Floor
__global__ void k_empty() {}

template <typename Fn>
double bench_ms(Fn fn, int warmup = 3, int reps = 11) {
    for (int i = 0; i < warmup; ++i) fn();
    HIP_CHECK(hipDeviceSynchronize());
    hipEvent_t s, e;
    HIP_CHECK(hipEventCreate(&s));
    HIP_CHECK(hipEventCreate(&e));
    std::vector<float> t(reps);
    for (int i = 0; i < reps; ++i) {
        HIP_CHECK(hipEventRecord(s));
        fn();
        HIP_CHECK(hipEventRecord(e));
        HIP_CHECK(hipEventSynchronize(e));
        HIP_CHECK(hipEventElapsedTime(&t[i], s, e));
    }
    HIP_CHECK(hipEventDestroy(s));
    HIP_CHECK(hipEventDestroy(e));
    std::sort(t.begin(), t.end());
    return (double)t[reps / 2];
}

int main() {
    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    int num_wgp = prop.multiProcessorCount;
    printf("==================================================================================\n");
    printf("RDNA 3.5 (%s) DECODE MEMORY-SUBSYSTEM & COMPUTE-OVERLAP CALIBRATION\n", prop.gcnArchName);
    printf("Device: %s | WGPs: %d | CUs: %d | SIMD32s: %d\n", prop.name, num_wgp, num_wgp * 2, num_wgp * 4);
    printf("==================================================================================\n\n");

    const size_t BYTES = 256ULL * 1024 * 1024; // 256 MiB = 8x MALL (100% DRAM)
    const size_t NVEC = BYTES / 16;
    const size_t MASK = NVEC - 1;

    u32x4 *d_src = nullptr, *d_dst = nullptr;
    uint32_t *d_outu = nullptr;
    float *d_outf = nullptr;
    HIP_CHECK(hipMalloc(&d_src, BYTES));
    HIP_CHECK(hipMalloc(&d_dst, BYTES));
    HIP_CHECK(hipMalloc(&d_outu, 256));
    HIP_CHECK(hipMalloc(&d_outf, 256));
    HIP_CHECK(hipMemset(d_src, 0x5a, BYTES));
    HIP_CHECK(hipMemset(d_dst, 0x00, BYTES));

    // -------------------------------------------------------------------------
    // EXP 1: Pointer-Chase Latency (L0 -> L1 -> L2 -> MALL -> DRAM -> TLB)
    // -------------------------------------------------------------------------
    printf("--- 1. Pointer-Chase Latency Sweep (L0 -> L1 -> L2 -> MALL -> DRAM -> TLB) ---\n");
    {
        uint32_t *d_chain = nullptr;
        size_t max_c = 128ULL * 1024 * 1024;
        HIP_CHECK(hipMalloc(&d_chain, max_c));
        struct LCase { const char* name; size_t bytes; size_t stride_b; int steps; };
        LCase lcases[] = {
            {"L0   (16 KiB, 64B)",      16ULL*1024,       64,   200000},
            {"L1   (128 KiB, 128B)",   128ULL*1024,      128,   200000},
            {"L2   (1 MiB, 256B)",       1ULL*1024*1024, 256,   100000},
            {"MALL (16 MiB, 256B)",     16ULL*1024*1024, 256,    60000},
            {"MALL (28 MiB, 256B)",     28ULL*1024*1024, 256,    60000},
            {"DRAM (64 MiB, 256B)",     64ULL*1024*1024, 256,    40000},
            {"DRAM (128 MiB, 4KB)",    128ULL*1024*1024, 4096,   30000},
            {"DRAM+TLB (128 MiB, 64KB)",128ULL*1024*1024, 65536, 30000},
        };
        for (auto& lc : lcases) {
            size_t n_nodes = lc.bytes / lc.stride_b;
            size_t stride_u32 = lc.stride_b / 4;
            std::vector<uint32_t> order(n_nodes);
            std::iota(order.begin(), order.end(), 0);
            // Deterministic LCG permutation (Fisher-Yates) to defeat hardware prefetcher
            uint32_t rng = 123456789u;
            for (size_t i = n_nodes - 1; i > 0; --i) {
                rng = rng * 1664525u + 1013904223u;
                std::swap(order[i], order[rng % (i + 1)]);
            }
            std::vector<uint32_t> h_chain(lc.bytes / 4, 0);
            for (size_t i = 0; i < n_nodes; ++i) {
                h_chain[order[i] * stride_u32] = (uint32_t)(order[(i + 1) % n_nodes] * stride_u32);
            }
            HIP_CHECK(hipMemcpy(d_chain, h_chain.data(), lc.bytes, hipMemcpyHostToDevice));
            double ms = bench_ms([&]{ k_pchase<<<1, 32>>>(d_chain, d_outu, lc.steps); }, 2, 7);
            double ns = (ms * 1e6) / lc.steps;
            printf("  %-28s : %6.1f ns (~%5.0f cyc @ 2.9GHz)\n", lc.name, ns, ns * 2.9);
        }
        HIP_CHECK(hipFree(d_chain));
    }

    // -------------------------------------------------------------------------
    // EXP 2: MLP & Load-Width Saturation Curve (Little's Law)
    // -------------------------------------------------------------------------
    printf("\n--- 2. MLP Saturation Sweep (256 MiB DRAM, NT b128, Grid x Block x Unroll) ---\n");
    {
        int grids[] = {1, 2, 4, 8, 10, 20, 40, 80, 160, 320, 640};
        for (int g : grids) {
            double ms_u1 = bench_ms([&]{ k_stream_b128<1, true><<<g, 256>>>(d_src, d_outu, NVEC); }, 2, 9);
            double ms_u4 = bench_ms([&]{ k_stream_b128<4, true><<<g, 256>>>(d_src, d_outu, NVEC); }, 2, 9);
            double bw1 = (BYTES / (ms_u1 * 1e-3)) / 1e9;
            double bw4 = (BYTES / (ms_u4 * 1e-3)) / 1e9;
            // Theoretical bytes in flight per WG: 256 threads * 16 B * UNROLL
            double kb1 = (double)std::min(g, 80) * 256 * 16 * 1 / 1024.0;
            double kb4 = (double)std::min(g, 80) * 256 * 16 * 4 / 1024.0;
            printf("  Grid=%3d x 256t | U=1: %6.1f GB/s (~%4.0f KiB/flight) | U=4: %6.1f GB/s (~%5.0f KiB/flight)\n",
                   g, bw1, kb1, bw4, kb4);
        }
        printf("\n--- 2b. Load Width & Cache Policy (Grid=320 x 256t, 256 MiB DRAM) ---\n");
        auto show_w = [&](const char* lbl, double ms) {
            printf("  %-26s : %6.3f ms | %6.1f GB/s\n", lbl, ms, (BYTES / (ms * 1e-3)) / 1e9);
        };
        show_w("b128 default (U=2)", bench_ms([&]{ k_stream_b128<2, false><<<320, 256>>>(d_src, d_outu, NVEC); }));
        show_w("b128 NT slc/dlc (U=2)", bench_ms([&]{ k_stream_b128<2, true><<<320, 256>>>(d_src, d_outu, NVEC); }));
        show_w("b128 NT slc/dlc (U=4)", bench_ms([&]{ k_stream_b128<4, true><<<320, 256>>>(d_src, d_outu, NVEC); }));
        show_w("b128 NT slc/dlc (U=8)", bench_ms([&]{ k_stream_b128<8, true><<<320, 256>>>(d_src, d_outu, NVEC); }));
        show_w("b64  default (U=2)", bench_ms([&]{ k_stream_b64<false><<<320, 256>>>((const u32x2*)d_src, d_outu, BYTES/8); }));
        show_w("b64  NT slc/dlc (U=2)", bench_ms([&]{ k_stream_b64<true><<<320, 256>>>((const u32x2*)d_src, d_outu, BYTES/8); }));
        show_w("b32  default (U=4)", bench_ms([&]{ k_stream_b32<false><<<320, 256>>>((const uint32_t*)d_src, d_outu, BYTES/4); }));
        show_w("b32  NT slc/dlc (U=4)", bench_ms([&]{ k_stream_b32<true><<<320, 256>>>((const uint32_t*)d_src, d_outu, BYTES/4); }));
    }

    // -------------------------------------------------------------------------
    // EXP 3: DRAM Bank/Channel Interleaving & Row-Buffer Probes
    // -------------------------------------------------------------------------
    printf("\n--- 3a. Multi-WG Stride Aliasing (20 WGPs x 4 WG/WGP = 80 WGs, 64 MiB read) ---\n");
    {
        // 80 WGs * 256 threads * 16 B * 200 iters = 65.536 MiB
        const int G = 80, B = 256, ITERS = 200;
        const double total_b = (double)G * B * 16.0 * ITERS;
        size_t strides_b[] = {
            4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288,
            1048576, 2097152, 4194304,
            // Non-power-of-2 padded strides (+256 B / +512 B) to break channel/bank aliasing!
            4096 + 256, 65536 + 256, 1048576 + 256, 1048576 + 512, 2097152 + 256
        };
        for (size_t sb : strides_b) {
            double ms = bench_ms([&]{ k_wg_channel_alias<<<G, B>>>(d_src, d_outu, MASK, sb / 16, ITERS); }, 2, 9);
            printf("  WG stride = %9zu B (%7.2f KiB) : %6.3f ms | %6.1f GB/s\n",
                   sb, sb / 1024.0, ms, (total_b / (ms * 1e-3)) / 1e9);
        }
    }

    printf("\n--- 3b. Per-Thread Stride Sweep (Coalescing / Cache Line / Bank Interleave) ---\n");
    {
        // 320 * 256 = 81920 threads * 64 iters * 16 B = 83.88 MiB
        const int G = 320, B = 256, ITERS = 64;
        const double total_b = (double)G * B * 16.0 * ITERS;
        size_t s_vecs[] = {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 17, 65, 257};
        for (size_t sv : s_vecs) {
            double ms = bench_ms([&]{ k_elem_stride<<<G, B>>>(d_src, d_outu, MASK, sv, ITERS); }, 2, 9);
            printf("  Thread stride = %5zu B (%4zu x 16B) : %6.3f ms | %6.1f GB/s\n",
                   sv * 16, sv, ms, (total_b / (ms * 1e-3)) / 1e9);
        }
    }

    printf("\n--- 3c. Random-Row Burst-Length Sweep (MoE Expert / Sparse Row Fetch vs Row-Buffer) ---\n");
    {
        // Total read per wave fixed at 128 * 32 * 16 B = 64 KiB; 1280 waves -> 80 MiB total!
        const int G = 160, B = 256; // 1280 waves
        const double total_b = (double)G * B * 16.0 * 128.0;
        auto run_burst = [&](const char* lbl, auto fn) {
            double ms = bench_ms(fn, 2, 9);
            printf("  %-32s : %6.3f ms | %6.1f GB/s\n", lbl, ms, (total_b / (ms * 1e-3)) / 1e9);
        };
        run_burst("Burst =   512 B/wave (1 x b128)",  [&]{ k_random_row_burst<1><<<G, B>>>(d_src, d_outu, MASK, 128); });
        run_burst("Burst =  1024 B/wave (2 x b128)",  [&]{ k_random_row_burst<2><<<G, B>>>(d_src, d_outu, MASK,  64); });
        run_burst("Burst =  2048 B/wave (4 x b128)",  [&]{ k_random_row_burst<4><<<G, B>>>(d_src, d_outu, MASK,  32); });
        run_burst("Burst =  4096 B/wave (8 x b128)",  [&]{ k_random_row_burst<8><<<G, B>>>(d_src, d_outu, MASK,  16); });
        run_burst("Burst =  8192 B/wave (16 x b128)", [&]{ k_random_row_burst<16><<<G, B>>>(d_src, d_outu, MASK,  8); });
        run_burst("Burst = 16384 B/wave (32 x b128)", [&]{ k_random_row_burst<32><<<G, B>>>(d_src, d_outu, MASK,  4); });
        run_burst("Burst = 32768 B/wave (64 x b128)", [&]{ k_random_row_burst<64><<<G, B>>>(d_src, d_outu, MASK,  2); });
    }

    // -------------------------------------------------------------------------
    // EXP 4: Read/Write Turnaround & MALL (32 MiB) Residency Protection
    // -------------------------------------------------------------------------
    printf("\n--- 4a. Read / Write / Turnaround Matrix (256 MiB DRAM) ---\n");
    {
        auto show_rw = [&](const char* lbl, double bytes_moved, double ms) {
            printf("  %-32s : %6.3f ms | %6.1f GB/s\n", lbl, ms, (bytes_moved / (ms * 1e-3)) / 1e9);
        };
        show_rw("Pure Write (default)", BYTES, bench_ms([&]{ k_write_b128<false, false><<<320, 256>>>(d_dst, NVEC); }));
        show_rw("Pure Write (NT slc/dlc)", BYTES, bench_ms([&]{ k_write_b128<false, true><<<320, 256>>>(d_dst, NVEC); }));
        show_rw("Copy 1R:1W (default)", BYTES * 2.0, bench_ms([&]{ k_rw_ratio<false, false, 1><<<320, 256>>>(d_src, d_dst, NVEC); }));
        show_rw("Copy 1R:1W (NT R + NT W)", BYTES * 2.0, bench_ms([&]{ k_rw_ratio<true, true, 1><<<320, 256>>>(d_src, d_dst, NVEC); }));
        show_rw("Mix  4R:1W (NT R + NT W)", BYTES * 1.25, bench_ms([&]{ k_rw_ratio<true, true, 4><<<320, 256>>>(d_src, d_dst, NVEC); }));
        show_rw("Mix  8R:1W (NT R + NT W)", BYTES * 1.125, bench_ms([&]{ k_rw_ratio<true, true, 8><<<320, 256>>>(d_src, d_dst, NVEC); }));
    }

    printf("\n--- 4b. MALL (32 MiB) Protection Test (Hot GDN/KV State vs 128 MiB Weight Stream) ---\n");
    {
        size_t hot_sizes[] = {8ULL*1024*1024, 16ULL*1024*1024, 24ULL*1024*1024};
        for (size_t hsz : hot_sizes) {
            u32x4 *d_hot = nullptr;
            HIP_CHECK(hipMalloc(&d_hot, hsz));
            HIP_CHECK(hipMemset(d_hot, 0x33, hsz));
            size_t hvec = hsz / 16;
            size_t cold_vec = (128ULL * 1024 * 1024) / 16;
            // Warm hot in MALL, then measure hot read directly (baseline MALL hit)
            auto measure_after = [&](int mode) {
                hipEvent_t s, e;
                HIP_CHECK(hipEventCreate(&s)); HIP_CHECK(hipEventCreate(&e));
                std::vector<float> times(9);
                for (int r = 0; r < 9; ++r) {
                    // Warm hot into MALL
                    k_read_hot<<<160, 256>>>(d_hot, d_outu, hvec, 4);
                    // Stream 128 MiB cold weights
                    if (mode == 1) k_stream_b128<4, false><<<320, 256>>>(d_src, d_outu, cold_vec);
                    if (mode == 2) k_stream_b128<4, true><<<320, 256>>>(d_src, d_outu, cold_vec);
                    HIP_CHECK(hipEventRecord(s));
                    k_read_hot<<<160, 256>>>(d_hot, d_outu, hvec, 1);
                    HIP_CHECK(hipEventRecord(e));
                    HIP_CHECK(hipEventSynchronize(e));
                    HIP_CHECK(hipEventElapsedTime(&times[r], s, e));
                }
                HIP_CHECK(hipEventDestroy(s)); HIP_CHECK(hipEventDestroy(e));
                std::sort(times.begin(), times.end());
                return (hsz / (times[4] * 1e-3)) / 1e9;
            };
            double bw_warm = measure_after(0);
            double bw_def  = measure_after(1);
            double bw_nt   = measure_after(2);
            printf("  Hot=%2zu MiB | Direct MALL: %6.1f GB/s | After Default 128M: %6.1f GB/s | After NT(slc/dlc) 128M: %6.1f GB/s\n",
                   hsz / (1024 * 1024), bw_warm, bw_def, bw_nt);
            HIP_CHECK(hipFree(d_hot));
        }
    }

    // -------------------------------------------------------------------------
    // EXP 5: Memory-Bound-During-Compute Overlap Roofline Curve
    // -------------------------------------------------------------------------
    printf("\n--- 5a. Memory-Bound Compute-Overlap Roofline (256 MiB DRAM + VALU FMAs per 16B) ---\n");
    {
        auto test_ov = [&](int ops, auto fn_lock, auto fn_swp) {
            double ms_l = bench_ms(fn_lock, 2, 9);
            double ms_s = bench_ms(fn_swp,  2, 9);
            double bw_l = (BYTES / (ms_l * 1e-3)) / 1e9;
            double bw_s = (BYTES / (ms_s * 1e-3)) / 1e9;
            // Each FMA = 2 FLOPs; ops VALU FMAs per 16 B -> AI = (ops*2)/16 FLOP/B
            double ai = (ops * 2.0) / 16.0;
            double tf_s = (bw_s * ai) / 1e3;
            printf("  VALU=%3d FMA/16B (AI=%5.1f FLOP/B) | Lockstep: %6.1f GB/s | SWPipe(2-stg): %6.1f GB/s (%5.2f TF/s)\n",
                   ops, ai, bw_l, bw_s, tf_s);
        };
        test_ov(  0, [&]{ k_mem_compute_overlap<  0, false, true><<<320, 256>>>(d_src, d_outf, NVEC); },
                     [&]{ k_mem_compute_overlap<  0, true,  true><<<320, 256>>>(d_src, d_outf, NVEC); });
        test_ov(  8, [&]{ k_mem_compute_overlap<  8, false, true><<<320, 256>>>(d_src, d_outf, NVEC); },
                     [&]{ k_mem_compute_overlap<  8, true,  true><<<320, 256>>>(d_src, d_outf, NVEC); });
        test_ov( 16, [&]{ k_mem_compute_overlap< 16, false, true><<<320, 256>>>(d_src, d_outf, NVEC); },
                     [&]{ k_mem_compute_overlap< 16, true,  true><<<320, 256>>>(d_src, d_outf, NVEC); });
        test_ov( 32, [&]{ k_mem_compute_overlap< 32, false, true><<<320, 256>>>(d_src, d_outf, NVEC); },
                     [&]{ k_mem_compute_overlap< 32, true,  true><<<320, 256>>>(d_src, d_outf, NVEC); });
        test_ov( 64, [&]{ k_mem_compute_overlap< 64, false, true><<<320, 256>>>(d_src, d_outf, NVEC); },
                     [&]{ k_mem_compute_overlap< 64, true,  true><<<320, 256>>>(d_src, d_outf, NVEC); });
        test_ov(128, [&]{ k_mem_compute_overlap<128, false, true><<<320, 256>>>(d_src, d_outf, NVEC); },
                     [&]{ k_mem_compute_overlap<128, true,  true><<<320, 256>>>(d_src, d_outf, NVEC); });
        test_ov(256, [&]{ k_mem_compute_overlap<256, false, true><<<320, 256>>>(d_src, d_outf, NVEC); },
                     [&]{ k_mem_compute_overlap<256, true,  true><<<320, 256>>>(d_src, d_outf, NVEC); });
        test_ov(512, [&]{ k_mem_compute_overlap<512, false, true><<<320, 256>>>(d_src, d_outf, NVEC); },
                     [&]{ k_mem_compute_overlap<512, true,  true><<<320, 256>>>(d_src, d_outf, NVEC); });
    }

    printf("\n--- 5b. Warp-Reduction Drain Penalty (Short K-Loop Pipeline Drains, 256 MiB DRAM) ---\n");
    {
        auto test_red = [&](const char* lbl, auto fn) {
            double ms = bench_ms(fn, 2, 9);
            printf("  %-32s : %6.3f ms | %6.1f GB/s\n", lbl, ms, (BYTES / (ms * 1e-3)) / 1e9);
        };
        test_red("Reduce every  1 b128 (512B/w)",   [&]{ k_reduce_drain<1><<<320, 256>>>(d_src, d_outf, NVEC); });
        test_red("Reduce every  2 b128 (1KB/w)",    [&]{ k_reduce_drain<2><<<320, 256>>>(d_src, d_outf, NVEC); });
        test_red("Reduce every  4 b128 (2KB/w)",    [&]{ k_reduce_drain<4><<<320, 256>>>(d_src, d_outf, NVEC); });
        test_red("Reduce every  8 b128 (4KB/w)",    [&]{ k_reduce_drain<8><<<320, 256>>>(d_src, d_outf, NVEC); });
        test_red("Reduce every 32 b128 (16KB/w)",   [&]{ k_reduce_drain<32><<<320, 256>>>(d_src, d_outf, NVEC); });
    }

    // -------------------------------------------------------------------------
    // EXP 6: UMA Zero-Copy, SDMA (hipMemcpyAsync) & Kernel Dispatch / Graph Floor
    // -------------------------------------------------------------------------
    printf("\n--- 6a. UMA Allocation Types & SDMA (hipMemcpyAsync) vs Shader Copy ---\n");
    {
        u32x4 *h_pin = nullptr, *h_nc = nullptr;
        HIP_CHECK(hipHostMalloc(&h_pin, BYTES, hipHostMallocDefault));
        HIP_CHECK(hipHostMalloc(&h_nc,  BYTES, hipHostMallocNonCoherent));
        std::memset(h_pin, 0x22, BYTES);
        std::memset(h_nc,  0x33, BYTES);
        double ms_pin = bench_ms([&]{ k_stream_b128<4, true><<<320, 256>>>(h_pin, d_outu, NVEC); }, 2, 7);
        double ms_nc  = bench_ms([&]{ k_stream_b128<4, true><<<320, 256>>>(h_nc,  d_outu, NVEC); }, 2, 7);
        printf("  GPU NT Read hipHostMalloc(Default)     : %6.3f ms | %6.1f GB/s\n", ms_pin, (BYTES/(ms_pin*1e-3))/1e9);
        printf("  GPU NT Read hipHostMalloc(NonCoherent) : %6.3f ms | %6.1f GB/s\n", ms_nc,  (BYTES/(ms_nc*1e-3))/1e9);

        size_t csz[] = {4096, 65536, 262144, 2*1024*1024, 16*1024*1024, 64*1024*1024};
        for (size_t sz : csz) {
            double ms_d2d = bench_ms([&]{ HIP_CHECK(hipMemcpyAsync(d_dst, d_src, sz, hipMemcpyDeviceToDevice, 0)); }, 3, 15);
            double ms_h2d = bench_ms([&]{ HIP_CHECK(hipMemcpyAsync(d_dst, h_pin, sz, hipMemcpyHostToDevice, 0)); }, 3, 15);
            double ms_d2h = bench_ms([&]{ HIP_CHECK(hipMemcpyAsync(h_pin, d_src, sz, hipMemcpyDeviceToHost, 0)); }, 3, 15);
            printf("  DMA %8zu B | D2D: %6.3f ms (%5.1f GB/s) | H2D: %6.3f ms (%5.1f GB/s) | D2H: %6.3f ms (%5.1f GB/s)\n",
                   sz, ms_d2d, (sz*2.0/(ms_d2d*1e-3))/1e9, ms_h2d, (sz/(ms_h2d*1e-3))/1e9, ms_d2h, (sz/(ms_d2h*1e-3))/1e9);
        }
        HIP_CHECK(hipHostFree(h_pin));
        HIP_CHECK(hipHostFree(h_nc));
    }

    printf("\n--- 6b. Kernel Launch & HIP Graph Replay Floor (1000 empty dispatches) ---\n");
    {
        const int N = 1000;
        double ms_stream = bench_ms([&]{
            for (int i = 0; i < N; ++i) k_empty<<<1, 32>>>();
        }, 2, 11);
        hipGraph_t g;
        hipGraphExec_t ge;
        hipStream_t st;
        HIP_CHECK(hipStreamCreate(&st));
        HIP_CHECK(hipStreamBeginCapture(st, hipStreamCaptureModeGlobal));
        for (int i = 0; i < N; ++i) k_empty<<<1, 32, 0, st>>>();
        HIP_CHECK(hipStreamEndCapture(st, &g));
        HIP_CHECK(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0));
        double ms_graph = bench_ms([&]{ HIP_CHECK(hipGraphLaunch(ge, st)); }, 2, 11);
        printf("  Stream launch (1000 empty)    : %6.3f ms -> %.2f us/dispatch\n", ms_stream, ms_stream * 1000.0 / N);
        printf("  HIP Graph replay (1000 empty) : %6.3f ms -> %.2f us/node\n", ms_graph, ms_graph * 1000.0 / N);
        HIP_CHECK(hipGraphExecDestroy(ge));
        HIP_CHECK(hipGraphDestroy(g));
        HIP_CHECK(hipStreamDestroy(st));
    }

    HIP_CHECK(hipFree(d_src));
    HIP_CHECK(hipFree(d_dst));
    HIP_CHECK(hipFree(d_outu));
    HIP_CHECK(hipFree(d_outf));
    return 0;
}
