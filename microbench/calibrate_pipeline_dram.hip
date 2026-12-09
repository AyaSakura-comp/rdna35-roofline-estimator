// RDNA 3.5 (gfx1151 / Radeon 8060S Strix Halo) Deep Silicon Calibration Suite:
//   Part 1: Internal WGP/SIMD32 Pipeline (WMMA iu8/bf16 ILP, wave occupancy, LDS/VMEM/TRANS co-issue,
//           LDS bank conflicts, s_barrier latency, sustained TDP clock throttling)
//   Part 2: LPDDR5X-8000 DRAM Controller, Sub-Channel/Bank/Row-Buffer Hashing, Bank-Conflict Latency,
//           Open-Page vs Row-Miss Cycle Time (tRC/tRP+tRCD), Read/Write Turnaround, and
//           Qwen-Image-2.1 Exact Matrix Stride (K=4096 / 12288) Camping & GL2/MALL Partition Sweeps.

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cmath>

#define HIP_CHECK(cmd) do { \
    hipError_t _e = (cmd); \
    if (_e != hipSuccess) { \
        fprintf(stderr, "HIP error %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(_e)); \
        exit(1); \
    } \
} while (0)

typedef int      i4v    __attribute__((ext_vector_type(4)));
typedef int      i8v    __attribute__((ext_vector_type(8)));
typedef __bf16   bf16v  __attribute__((ext_vector_type(16)));
typedef float    f8v    __attribute__((ext_vector_type(8)));
typedef uint32_t u32x4  __attribute__((ext_vector_type(4)));

static __device__ __forceinline__ u32x4 ld_nt(const u32x4* p) {
    return __builtin_nontemporal_load(p);
}
static __device__ __forceinline__ uint64_t ld_nt_u64(const uint64_t* p) {
    return __builtin_nontemporal_load(p);
}

// ============================================================================
// PART 1: INTERNAL PIPELINE MICROBENCHMARKS
// ============================================================================

// 1A. Pure WMMA iu8 with NACC independent accumulators (probes II, latency, ILP saturation)
template <int NACC, int ITERS>
__global__ void k_wmma_iu8_ilp(int* out) {
    i4v a = {0x01020304, 0x05060708, 0x090a0b0c, 0x0d0e0f10};
    i4v b = {0x11121314, 0x15161718, 0x191a1b1c, 0x1d1e1f20};
    a[0] += (int)threadIdx.x;
    i8v c[NACC];
    #pragma unroll
    for (int k = 0; k < NACC; ++k) c[k] = i8v{k, 0, 0, 0, 0, 0, 0, 0};
    for (int it = 0; it < ITERS; ++it) {
        #pragma unroll
        for (int r = 0; r < 16 / NACC; ++r) {
            #pragma unroll
            for (int k = 0; k < NACC; ++k) {
                c[k] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c[k], false);
            }
        }
    }
    int s = 0;
    #pragma unroll
    for (int k = 0; k < NACC; ++k) s += c[k][0];
    if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = s;
}

// 1B. Pure WMMA bf16 with NACC independent accumulators
template <int NACC, int ITERS>
__global__ void k_wmma_bf16_ilp(float* out) {
    bf16v a, b;
    #pragma unroll
    for (int i = 0; i < 16; ++i) { a[i] = (__bf16)0.01f; b[i] = (__bf16)0.01f; }
    f8v c[NACC];
    #pragma unroll
    for (int k = 0; k < NACC; ++k) c[k] = f8v{0, 0, 0, 0, 0, 0, 0, 0};
    for (int it = 0; it < ITERS; ++it) {
        #pragma unroll
        for (int r = 0; r < 16 / NACC; ++r) {
            #pragma unroll
            for (int k = 0; k < NACC; ++k) {
                c[k] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c[k]);
            }
        }
    }
    float s = 0.0f;
    #pragma unroll
    for (int k = 0; k < NACC; ++k) s += c[k][0];
    if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = s;
}

// 1C. WMMA iu8 + LDS ds_load_b128 co-issue (exact 4x4=0.5, 2x2=1.0, 1x1=2.0 b128/WMMA + bank conflict stride!)
template <int LDS_NUM, int LDS_DEN, int BANK_STRIDE, int ITERS>
__global__ void k_wmma_iu8_lds(int* out, int seed) {
    __shared__ __align__(16) u32x4 smem[1024]; // 16 KiB
    int tid = threadIdx.x;
    for (int i = tid; i < 1024; i += blockDim.x) smem[i] = u32x4{(uint32_t)(i + seed), 1u, 2u, 3u};
    __syncthreads();
    i4v a = {0x01020304, 0x05060708, 0x090a0b0c, 0x0d0e0f10};
    i4v b = {0x11121314, 0x15161718, 0x191a1b1c, 0x1d1e1f20};
    i8v c[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) c[k] = i8v{0, 0, 0, 0, 0, 0, 0, 0};
    uint32_t lacc = 0;
    int idx = (tid * BANK_STRIDE) & 1023;
    for (int it = 0; it < ITERS; ++it) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int step = r * 4 + k;
                c[k] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c[k], false);
                if constexpr (LDS_NUM > 0) {
                    if ((step % LDS_DEN) == 0) {
                        #pragma unroll
                        for (int l = 0; l < LDS_NUM; ++l) {
                            u32x4 v = smem[(idx + l * 32 + step * 16) & 1023];
                            lacc ^= v[0];
                        }
                    }
                }
            }
        }
        idx = (idx + 17) & 1023;
        a[0] = (int)(lacc & 0x0F0F0F0Fu);
    }
    if (tid == 0 && blockIdx.x == 0) out[0] = c[0][0] + c[1][0] + c[2][0] + c[3][0] + (int)lacc;
}

// 1D. WMMA bf16 + TRANS (v_exp_f32) co-issue (FlashAttention softmax overlap!)
template <int EXP_PER_WMMA, int ITERS>
__global__ void k_wmma_bf16_trans(float* out) {
    bf16v a, b;
    #pragma unroll
    for (int i = 0; i < 16; ++i) { a[i] = (__bf16)0.01f; b[i] = (__bf16)0.01f; }
    f8v c[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) c[k] = f8v{0, 0, 0, 0, 0, 0, 0, 0};
    float x0 = -0.1f - (threadIdx.x & 31) * 0.01f;
    float x1 = -0.2f - (threadIdx.x & 31) * 0.01f;
    float esum = 0.0f;
    for (int it = 0; it < ITERS; ++it) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                c[k] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c[k]);
                #pragma unroll
                for (int e = 0; e < EXP_PER_WMMA; ++e) {
                    float t = __builtin_amdgcn_exp2f((e & 1) ? x1 : x0);
                    esum += t;
                    x0 = -0.1f - t * 0.01f;
                }
            }
        }
    }
    if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = c[0][0] + c[1][0] + c[2][0] + c[3][0] + esum;
}

// 1E. s_barrier + lgkmcnt(0) cost (1 WG/WGP vs 2 WG/WGP, 4w vs 8w vs 16w)
template <int ITERS>
__global__ void k_barrier_cost(int* out) {
    __shared__ int smem[256];
    int tid = threadIdx.x;
    smem[tid & 255] = tid;
    for (int it = 0; it < ITERS; ++it) {
        asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
        smem[(tid + it) & 255] = tid + it;
        asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    }
    if (tid == 0 && blockIdx.x == 0) out[0] = smem[0];
}

// 1F. WMMA iu8 + global_load_b128 co-issue (register prefetch inside GEMM compute loop)
template <int VMEM_PER_16WMMA, int ITERS>
__global__ void k_wmma_iu8_vmem(const u32x4* __restrict__ buf, size_t mask_vecs, int* out) {
    i4v a = {0x01020304, 0x05060708, 0x090a0b0c, 0x0d0e0f10};
    i4v b = {0x11121314, 0x15161718, 0x191a1b1c, 0x1d1e1f20};
    i8v c[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) c[k] = i8v{0, 0, 0, 0, 0, 0, 0, 0};
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    u32x4 r0 = {0, 0, 0, 0};
    for (int it = 0; it < ITERS; ++it) {
        #pragma unroll
        for (int k = 0; k < VMEM_PER_16WMMA; ++k) {
            size_t off = (tid + (size_t)(it * VMEM_PER_16WMMA + k) * 4096ULL) & mask_vecs;
            u32x4 v = ld_nt(buf + off);
            r0 ^= v;
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                c[k] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c[k], false);
            }
        }
        a[0] = (int)(r0[0] & 0x0F0F0F0Fu);
    }
    if (tid == 0) out[0] = c[0][0] + c[1][0] + c[2][0] + c[3][0] + (int)r0[0];
}

// ============================================================================
// PART 2: LPDDR5X DRAM CONTROLLER, BANK/ROW-BUFFER & MATRIX STRIDE PROBES
// ============================================================================

// 2A. Single-thread NT pointer-chase over K nodes spaced by STRIDE bytes!
//     Bypasses L0/L1/L2/MALL (slc dlc) -> probes exact DRAM row-hit vs row-conflict (tRP+tRCD)!
__global__ void k_dram_bank_pchase(const uint64_t* __restrict__ buf, uint64_t* out, int steps) {
    uint64_t idx = 0;
    for (int i = 0; i < steps; ++i) {
        idx = ld_nt_u64(buf + idx);
    }
    out[0] = idx;
}

// 2B. Multi-WG Power-of-Two Stride Sweep (NT b128):
//     Every wave reads sequential chunks spaced by `stride_bytes`, revealing exact
//     sub-channel aliasing AND single-bank row-buffer thrashing (tRC ceiling)!
__global__ void k_dram_stride_bw(const u32x4* __restrict__ src, uint32_t* out,
                                 size_t stride_vecs, size_t n_chunks, size_t total_vecs_mask) {
    uint32_t wid = ((uint32_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t nw = ((uint32_t)gridDim.x * blockDim.x) >> 5;
    uint32_t lane = threadIdx.x & 31;
    uint32_t acc = 0;
    // Each wave issues 16 x b128 (256 B = 2 cachelines = 1 sub-channel granule) at stride_vecs intervals
    // Only lanes 0..15 unique or all 32 lanes reading 512 B? Let's read 128 B (lanes 0..7) so a single
    // access hits strictly 1 sub-channel + 1 DRAM bank!
    for (size_t c = wid; c < n_chunks; c += nw) {
        size_t base = (c * stride_vecs) & total_vecs_mask;
        u32x4 v = ld_nt(src + base + (lane & 7));
        acc ^= v[0] ^ v[1] ^ v[2] ^ v[3];
    }
    if (wid == 0 && lane == 0) out[0] = acc;
}

// 2C. Address-Bit XOR Bank/SubChannel Pair Probe:
//     Two concurrent streams (or alternating accesses) separated by (1<<bitA) vs (1<<bitB)
//     to detect address-bit XOR hashing in the UMC DRAM controller.
__global__ void k_dram_2d_tile_bw(const u32x4* __restrict__ mat, uint32_t* out,
                                  int rows, int cols_vecs, int ld_vecs, int tile_m, int tile_k_vecs,
                                  int reps, int use_nt) {
    // Emulates GEMM weight loading: each WG reads a [tile_m x cols_vecs] strip of matrix with row stride ld_vecs
    int wg = blockIdx.x;
    int t = threadIdx.x;
    int srow = t >> 2;
    int sch = t & 3; // 4 x 16B = 64B (BK=64 INT8!)
    uint32_t acc = 0;
    for (int rep = 0; rep < reps; ++rep) {
        int r0 = ((wg + rep * 7) % (rows / tile_m)) * tile_m;
        for (int k0 = 0; k0 < cols_vecs; k0 += tile_k_vecs) {
            for (int dr = 0; dr < tile_m; dr += 64) {
                size_t off = (size_t)(r0 + dr + srow) * ld_vecs + k0 + sch;
                u32x4 v = use_nt ? ld_nt(mat + off) : mat[off];
                acc ^= v[0] ^ v[1] ^ v[2] ^ v[3];
            }
        }
    }
    if (wg == 0 && t == 0) out[0] = acc;
}

// 2D. MALL / GL2 Working-Set & Stride Bandwidth Curve (temporal reads)
__global__ void k_cache_ws_bw(const u32x4* __restrict__ src, uint32_t* out,
                              size_t ws_vecs, int iters) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint32_t acc = 0;
    for (int it = 0; it < iters; ++it) {
        for (size_t i = tid; i < ws_vecs; i += stride) {
            u32x4 v = src[i];
            acc ^= v[0] ^ v[1] ^ v[2] ^ v[3];
        }
    }
    if (tid == 0) out[0] = acc;
}

// 2E. Read/Write Turnaround & Mixed Ratio Sweep (NT b128)
template <int R_PER_W>
__global__ void k_dram_rw_ratio(const u32x4* __restrict__ src, u32x4* __restrict__ dst,
                                size_t n_vecs, uint32_t* out) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint32_t acc = 0;
    for (size_t i = tid; i + (size_t)R_PER_W * stride < n_vecs; i += (size_t)(R_PER_W + 1) * stride) {
        u32x4 sum = {0, 0, 0, 0};
        #pragma unroll
        for (int r = 0; r < R_PER_W; ++r) {
            u32x4 v = ld_nt(src + i + (size_t)r * stride);
            sum[0] ^= v[0]; sum[1] ^= v[1]; sum[2] ^= v[2]; sum[3] ^= v[3];
        }
        __builtin_nontemporal_store(sum, dst + i);
        acc ^= sum[0];
    }
    if (tid == 0) out[0] = acc;
}

template <typename Fn>
double bench_ms(Fn fn, int warmup = 3, int reps = 9) {
    for (int i = 0; i < warmup; ++i) fn();
    HIP_CHECK(hipDeviceSynchronize());
    hipEvent_t s, e;
    HIP_CHECK(hipEventCreate(&s)); HIP_CHECK(hipEventCreate(&e));
    std::vector<float> ts(reps);
    for (int i = 0; i < reps; ++i) {
        HIP_CHECK(hipEventRecord(s));
        fn();
        HIP_CHECK(hipEventRecord(e));
        HIP_CHECK(hipEventSynchronize(e));
        HIP_CHECK(hipEventElapsedTime(&ts[i], s, e));
    }
    HIP_CHECK(hipEventDestroy(s)); HIP_CHECK(hipEventDestroy(e));
    std::sort(ts.begin(), ts.end());
    return (double)ts[reps / 2];
}

int main() {
    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    const int num_wgp = prop.multiProcessorCount;
    const int num_simd = num_wgp * 4;
    const double REF_CLK = 2.90;
    printf("==================================================================================\n");
    printf("RDNA 3.5 (%s) DEEP PIPELINE & LPDDR5X DRAM BANK CALIBRATION\n", prop.gcnArchName);
    printf("WGPs=%d | CUs=%d | SIMD32=%d | RefClk=%.2f GHz\n", num_wgp, num_wgp*2, num_simd, REF_CLK);
    printf("==================================================================================\n\n");

    int* d_outi; float* d_outf; uint32_t* d_outu; uint64_t* d_out64;
    HIP_CHECK(hipMalloc(&d_outi, 256));
    HIP_CHECK(hipMalloc(&d_outf, 256));
    HIP_CHECK(hipMalloc(&d_outu, 256));
    HIP_CHECK(hipMalloc(&d_out64, 256));

    // ---- 1A. WMMA iu8 & bf16 ILP vs Wave Occupancy (1, 2, 4, 8 w/SIMD) ----
    printf("[1A] WMMA iu8 & bf16 Pipeline ILP vs Waves/SIMD (20 WGPs x 4 SIMD = 80 SIMD32)\n");
    for (int wps : {1, 2, 4, 8}) {
        int grid = num_wgp * (wps <= 4 ? 1 : (wps / 4));
        int block = (wps <= 4 ? wps * 4 : 16) * 32; // keep <= 512 threads/WG
        if (wps == 8) { grid = num_wgp * 2; block = 512; }
        if (wps == 4) { grid = num_wgp * 2; block = 256; }
        if (wps == 2) { grid = num_wgp * 1; block = 256; }
        if (wps == 1) { grid = num_wgp * 1; block = 128; }
        double tw = (double)grid * (block / 32);
        const int IT = 1024;
        double ops = tw * IT * 16.0 * 8192.0;
        double ms_i1 = bench_ms([&]{ k_wmma_iu8_ilp<1, IT><<<grid, block>>>(d_outi); });
        double ms_i2 = bench_ms([&]{ k_wmma_iu8_ilp<2, IT><<<grid, block>>>(d_outi); });
        double ms_i4 = bench_ms([&]{ k_wmma_iu8_ilp<4, IT><<<grid, block>>>(d_outi); });
        double ms_i8 = bench_ms([&]{ k_wmma_iu8_ilp<8, IT><<<grid, block>>>(d_outi); });
        double ms_b1 = bench_ms([&]{ k_wmma_bf16_ilp<1, IT><<<grid, block>>>(d_outf); });
        double ms_b4 = bench_ms([&]{ k_wmma_bf16_ilp<4, IT><<<grid, block>>>(d_outf); });
        printf("  %dw/SIMD (%3dx%3dt): iu8[1acc=%5.2f 2acc=%5.2f 4acc=%5.2f 8acc=%5.2f TOP/s] | bf16[1acc=%5.2f 4acc=%5.2f TF/s]\n",
               wps, grid, block,
               ops/(ms_i1*1e-3)/1e12, ops/(ms_i2*1e-3)/1e12, ops/(ms_i4*1e-3)/1e12, ops/(ms_i8*1e-3)/1e12,
               ops/(ms_b1*1e-3)/1e12, ops/(ms_b4*1e-3)/1e12);
    }

    // ---- 1B. Sustained TDP Clock Throttling Curve (short burst vs 200ms continuous WMMA iu8) ----
    printf("\n[1B] Sustained WMMA iu8 TDP Clock Curve (Grid=80 x 256t = 8w/SIMD)\n");
    {
        auto run_tdp = [&](const char* lbl, int iters) {
            double ops = 80.0 * 8.0 * iters * 16.0 * 8192.0;
            // Do 3 back-to-back runs and report 1st and 3rd to see thermal/TDP steady state
            hipEvent_t s, e; HIP_CHECK(hipEventCreate(&s)); HIP_CHECK(hipEventCreate(&e));
            float ms1 = 0, ms3 = 0;
            for (int r = 0; r < 4; ++r) {
                HIP_CHECK(hipEventRecord(s));
                if (iters == 256)       k_wmma_iu8_ilp<8, 256><<<80, 256>>>(d_outi);
                else if (iters == 2048) k_wmma_iu8_ilp<8, 2048><<<80, 256>>>(d_outi);
                else if (iters == 8192) k_wmma_iu8_ilp<8, 8192><<<80, 256>>>(d_outi);
                else                    k_wmma_iu8_ilp<8, 32768><<<80, 256>>>(d_outi);
                HIP_CHECK(hipEventRecord(e));
                HIP_CHECK(hipEventSynchronize(e));
                float t; HIP_CHECK(hipEventElapsedTime(&t, s, e));
                if (r == 0) ms1 = t;
                if (r == 3) ms3 = t;
            }
            HIP_CHECK(hipEventDestroy(s)); HIP_CHECK(hipEventDestroy(e));
            double tf3 = ops / (ms3 * 1e-3) / 1e12;
            double eff_clk = (tf3 * 1e12) / (num_simd * (8192.0 / 32.0)) / 1e9;
            printf("  %-18s: run1=%7.2f ms (%5.2f TOP/s) | steady=%7.2f ms (%5.2f TOP/s, eff_clk=%.2f GHz)\n",
                   lbl, ms1, ops/(ms1*1e-3)/1e12, ms3, tf3, eff_clk);
        };
        run_tdp("Burst (~1.5 ms)",   256);
        run_tdp("Medium (~12 ms)",  2048);
        run_tdp("Long (~50 ms)",    8192);
        run_tdp("Sustained (~200ms)", 32768);
    }

    // ---- 1C. WMMA iu8 + LDS ds_load_b128 Co-Issue & Bank Conflict Derating ----
    printf("\n[1C] WMMA iu8 + LDS ds_load_b128 Co-Issue & Bank-Conflict Curve (4w/SIMD & 8w/SIMD)\n");
    for (int grid : {40, 80}) {
        const int IT = 1024;
        double tw = grid * 8.0;
        double ops = tw * IT * 16.0 * 8192.0;
        auto run_lds = [&](const char* lbl, double ms) {
            printf("  [G=%2d, %dw/SIMD] %-30s: %6.3f ms | %5.2f TOP/s\n",
                   grid, grid/10, lbl, ms, ops/(ms*1e-3)/1e12);
        };
        run_lds("0.00 b128/WMMA (reg-only)",    bench_ms([&]{ k_wmma_iu8_lds<0, 1, 1, IT><<<grid, 256>>>(d_outi, 0); }));
        run_lds("0.50 b128/WMMA (4x4 i8 tile)", bench_ms([&]{ k_wmma_iu8_lds<1, 2, 1, IT><<<grid, 256>>>(d_outi, 0); }));
        run_lds("1.00 b128/WMMA (2x2 i8 tile)", bench_ms([&]{ k_wmma_iu8_lds<1, 1, 1, IT><<<grid, 256>>>(d_outi, 0); }));
        run_lds("2.00 b128/WMMA (1x1 i8 tile)", bench_ms([&]{ k_wmma_iu8_lds<2, 1, 1, IT><<<grid, 256>>>(d_outi, 0); }));
        run_lds("0.50 b128/WMMA (2-way bank)",  bench_ms([&]{ k_wmma_iu8_lds<1, 2, 2, IT><<<grid, 256>>>(d_outi, 0); }));
        run_lds("0.50 b128/WMMA (4-way bank)",  bench_ms([&]{ k_wmma_iu8_lds<1, 2, 4, IT><<<grid, 256>>>(d_outi, 0); }));
    }

    // ---- 1D. WMMA bf16 + TRANS (v_exp_f32) Co-Issue (FlashAttention) ----
    printf("\n[1D] WMMA bf16 + TRANS (v_exp_f32) Co-Issue (Grid=40 x 256t = 4w/SIMD & Grid=80 = 8w/SIMD)\n");
    for (int grid : {40, 80}) {
        const int IT = 1024;
        double ops = grid * 8.0 * IT * 16.0 * 8192.0;
        double m0 = bench_ms([&]{ k_wmma_bf16_trans<0, IT><<<grid, 256>>>(d_outf); });
        double m1 = bench_ms([&]{ k_wmma_bf16_trans<1, IT><<<grid, 256>>>(d_outf); });
        double m2 = bench_ms([&]{ k_wmma_bf16_trans<2, IT><<<grid, 256>>>(d_outf); });
        double m4 = bench_ms([&]{ k_wmma_bf16_trans<4, IT><<<grid, 256>>>(d_outf); });
        printf("  [G=%2d] 0 exp=%5.2f | 1 exp/W=%5.2f | 2 exp/W=%5.2f | 4 exp/W=%5.2f TF/s\n",
               grid, ops/(m0*1e-3)/1e12, ops/(m1*1e-3)/1e12, ops/(m2*1e-3)/1e12, ops/(m4*1e-3)/1e12);
    }

    // ---- 1E. Barrier latency ----
    printf("\n[1E] LDS_BARRIER (s_waitcnt lgkmcnt(0) + s_barrier) Latency\n");
    for (auto cfg : std::vector<std::pair<int,int>>{{20, 256}, {40, 256}, {20, 512}, {40, 512}}) {
        const int IT = 4096;
        double ms = bench_ms([&]{ k_barrier_cost<IT><<<cfg.first, cfg.second>>>(d_outi); });
        double ns_per_bar = (ms * 1e6) / (IT * 2.0);
        printf("  Grid=%2d x %3dt (%dwg/WGP): %6.3f ms | %6.1f ns/barrier (~%.0f cyc @ 2.9GHz)\n",
               cfg.first, cfg.second, cfg.first / 20, ms, ns_per_bar, ns_per_bar * REF_CLK);
    }

    // ---- PART 2: DRAM CONTROLLER, BANK/ROW-BUFFER, STRIDE & CACHE ----
    const size_t BUF_BYTES = 256ULL * 1024 * 1024;
    const size_t BUF_VECS = BUF_BYTES / 16;
    u32x4 *d_buf = nullptr, *d_dst = nullptr;
    HIP_CHECK(hipMalloc(&d_buf, BUF_BYTES));
    HIP_CHECK(hipMalloc(&d_dst, BUF_BYTES));
    HIP_CHECK(hipMemset(d_buf, 0x33, BUF_BYTES));
    HIP_CHECK(hipMemset(d_dst, 0x00, BUF_BYTES));

    // ---- 1F. WMMA iu8 + global_load_b128 NT co-issue ----
    printf("\n[1F] WMMA iu8 + global_load_b128 NT Co-Issue (Grid=40 x 256t = 4w/SIMD)\n");
    {
        const int IT = 1024;
        double ops = 40.0 * 8.0 * IT * 16.0 * 8192.0;
        double m0 = bench_ms([&]{ k_wmma_iu8_vmem<0, IT><<<40, 256>>>(d_buf, BUF_VECS - 1, d_outi); });
        double m2 = bench_ms([&]{ k_wmma_iu8_vmem<2, IT><<<40, 256>>>(d_buf, BUF_VECS - 1, d_outi); });
        double m4 = bench_ms([&]{ k_wmma_iu8_vmem<4, IT><<<40, 256>>>(d_buf, BUF_VECS - 1, d_outi); });
        double m6 = bench_ms([&]{ k_wmma_iu8_vmem<6, IT><<<40, 256>>>(d_buf, BUF_VECS - 1, d_outi); });
        printf("  0 ld/16W=%5.2f | 2 ld/16W=%5.2f | 4 ld/16W=%5.2f | 6 ld/16W=%5.2f TOP/s\n",
               ops/(m0*1e-3)/1e12, ops/(m2*1e-3)/1e12, ops/(m4*1e-3)/1e12, ops/(m6*1e-3)/1e12);
    }

    // ---- 2A. DRAM Bank/Row-Buffer Conflict Latency Matrix (NT pointer chase, bypasses MALL!) ----
    printf("\n[2A] LPDDR5X DRAM Bank/Row-Conflict Latency Matrix (NT slc/dlc pointer chase, K=2..32 nodes @ stride 2^b)\n");
    printf("     Reveals exact row-buffer boundary, bank bits, and tRP+tRCD row-miss penalty!\n");
    {
        uint64_t* h_ring = (uint64_t*)malloc(BUF_BYTES);
        std::memset(h_ring, 0, BUF_BYTES);
        const int STEPS = 20000;
        printf("  %-10s | %8s | %8s | %8s | %8s | %8s\n", "Stride", "K=2(ns)", "K=4(ns)", "K=8(ns)", "K=16(ns)", "K=32(ns)");
        for (int b = 8; b <= 22; ++b) {
            size_t stride_b = 1ULL << b;
            size_t stride_u64 = stride_b / 8;
            double lats[5];
            int ks[5] = {2, 4, 8, 16, 32};
            for (int ki = 0; ki < 5; ++ki) {
                int K = ks[ki];
                if ((size_t)K * stride_b > BUF_BYTES) { lats[ki] = -1.0; continue; }
                for (int j = 0; j < K; ++j) {
                    size_t cur = (size_t)j * stride_u64;
                    size_t nxt = (size_t)((j + 1) % K) * stride_u64;
                    h_ring[cur] = nxt;
                }
                // Copy only the touched region or sparse copy
                for (int j = 0; j < K; ++j) {
                    size_t off = (size_t)j * stride_u64;
                    HIP_CHECK(hipMemcpy(((uint64_t*)d_buf) + off, h_ring + off, 8, hipMemcpyHostToDevice));
                }
                double ms = bench_ms([&]{ k_dram_bank_pchase<<<1, 1>>>((const uint64_t*)d_buf, d_out64, STEPS); }, 1, 5);
                lats[ki] = (ms * 1e6) / STEPS;
            }
            printf("  2^%-2d (%5zuK) | %8.1f | %8.1f | %8.1f | %8.1f | %8.1f\n",
                   b, stride_b >= 1024 ? stride_b/1024 : 0, lats[0], lats[1], lats[2], lats[3], lats[4]);
        }
        free(h_ring);
    }

    // ---- 2B. Multi-WG Power-of-Two Stride Bandwidth Sweep (Sub-Channel & Bank-Group Aliasing) ----
    printf("\n[2B] Multi-WG Stride Bandwidth Sweep (128B/chunk NT, 16 MiB payload across 131072 chunks)\n");
    printf("     Detects sub-channel aliasing (2^8..2^11) AND per-bank row-thrashing (tRC)!\n");
    {
        HIP_CHECK(hipMemset(d_buf, 0x55, BUF_BYTES));
        const size_t n_chunks = 131072; // 131072 * 128B = 16 MiB payload
        const double pay = (double)n_chunks * 128.0;
        for (int b = 7; b <= 21; ++b) {
            size_t sb = 1ULL << b;
            size_t sv = sb / 16;
            double ms = bench_ms([&]{ k_dram_stride_bw<<<160, 256>>>(d_buf, d_outu, sv, n_chunks, BUF_VECS - 1); });
            printf("  Stride = 2^%-2d (%7zu B) : %6.3f ms | %6.1f GB/s\n", b, sb, ms, (pay/(ms*1e-3))/1e9);
        }
        // Also test odd/padded strides near 4096 B and 12288 B!
        for (size_t sb : {(size_t)4096, (size_t)4096+128, (size_t)4096+256, (size_t)4096+512, (size_t)12288, (size_t)12288+256, (size_t)16384, (size_t)16384+256}) {
            double ms = bench_ms([&]{ k_dram_stride_bw<<<160, 256>>>(d_buf, d_outu, sb/16, n_chunks, BUF_VECS - 1); });
            printf("  Stride = %8zu B        : %6.3f ms | %6.1f GB/s\n", sb, ms, (pay/(ms*1e-3))/1e9);
        }
    }

    // ---- 2C. Qwen-Image-2.1 Exact 2D Matrix Row-Stride Camping Test (K=4096 vs padded, K=12288) ----
    printf("\n[2C] Qwen-Image-2.1 2D Weight-Tile DRAM/MALL Camping Test (128x64 tiles, NT vs Temporal)\n");
    {
        struct Case { const char* name; int rows; int cols; int ld; };
        Case cases[] = {
            {"[4096x4096]   ld=4096  (pow2)",  4096, 4096, 4096},
            {"[4096x4096]   ld=4224  (+128B)", 4096, 4096, 4224},
            {"[4096x4096]   ld=4352  (+256B)", 4096, 4096, 4352},
            {"[24576x4096]  ld=4096  (pow2)", 24576, 4096, 4096},
            {"[24576x4096]  ld=4352  (+256B)",24576, 4096, 4352},
            {"[4096x12288]  ld=12288 (3x4K)",  4096,12288,12288},
            {"[4096x12288]  ld=12544 (+256B)", 4096,12288,12544},
        };
        for (auto& c : cases) {
            int grid = c.rows / 128;
            int reps = (c.rows == 24576) ? 4 : 16;
            double bytes = (double)c.rows * c.cols * reps;
            double ms_t  = bench_ms([&]{ k_dram_2d_tile_bw<<<grid, 256>>>(d_buf, d_outu, c.rows, c.cols/16, c.ld/16, 128, 4, reps, 0); });
            double ms_nt = bench_ms([&]{ k_dram_2d_tile_bw<<<grid, 256>>>(d_buf, d_outu, c.rows, c.cols/16, c.ld/16, 128, 4, reps, 1); });
            printf("  %-32s: Temp=%6.1f GB/s (%5.2fms) | NT=%6.1f GB/s (%5.2fms)\n",
                   c.name, (bytes/(ms_t*1e-3))/1e9, ms_t, (bytes/(ms_nt*1e-3))/1e9, ms_nt);
        }
    }

    // ---- 2D. GL2 (2 MiB) & MALL (32 MiB) Working-Set Bandwidth Ladder ----
    printf("\n[2D] Cache Hierarchy Working-Set Bandwidth Ladder (Temporal b128, Grid=160 x 256t)\n");
    for (int mb_x2 : {1, 2, 4, 8, 16, 32, 48, 60, 64, 80, 128, 256}) {
        size_t bytes = (size_t)mb_x2 * 512ULL * 1024ULL; // half-MiB steps
        int iters = std::max(4, (int)(512 / mb_x2));
        double total = (double)bytes * iters;
        double ms = bench_ms([&]{ k_cache_ws_bw<<<160, 256>>>(d_buf, d_outu, bytes / 16, iters); });
        printf("  WS = %5.1f MiB : %6.3f ms | %7.1f GB/s\n", bytes / (1024.0*1024.0), ms, (total/(ms*1e-3))/1e9);
    }

    // ---- 2E. DRAM Read/Write Turnaround Sweep (1:1, 2:1, 4:1, 8:1) ----
    printf("\n[2E] LPDDR5X Read/Write Turnaround Sweep (256 MiB NT b128, Grid=160 x 256t)\n");
    {
        auto test_rw = [&](const char* lbl, int rpw, auto fn) {
            double ms = bench_ms(fn);
            // Effective total DRAM traffic = BUF_BYTES (R+W combined across chunks)
            printf("  %-14s : %6.3f ms | %6.1f GB/s\n", lbl, ms, (BUF_BYTES / (ms * 1e-3)) / 1e9);
        };
        test_rw("1R:1W (50% W)", 1, [&]{ k_dram_rw_ratio<1><<<160, 256>>>(d_buf, d_dst, BUF_VECS, d_outu); });
        test_rw("2R:1W (33% W)", 2, [&]{ k_dram_rw_ratio<2><<<160, 256>>>(d_buf, d_dst, BUF_VECS, d_outu); });
        test_rw("4R:1W (20% W)", 4, [&]{ k_dram_rw_ratio<4><<<160, 256>>>(d_buf, d_dst, BUF_VECS, d_outu); });
        test_rw("8R:1W (11% W)", 8, [&]{ k_dram_rw_ratio<8><<<160, 256>>>(d_buf, d_dst, BUF_VECS, d_outu); });
    }

    HIP_CHECK(hipFree(d_buf)); HIP_CHECK(hipFree(d_dst));
    HIP_CHECK(hipFree(d_outi)); HIP_CHECK(hipFree(d_outf));
    HIP_CHECK(hipFree(d_outu)); HIP_CHECK(hipFree(d_out64));
    return 0;
}
