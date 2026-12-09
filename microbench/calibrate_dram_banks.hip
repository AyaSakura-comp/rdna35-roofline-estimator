// Surgical LPDDR5X-8000 DRAM Controller, Sub-Channel, Bank/Bank-Group, Row-Buffer,
// XOR-Hash, and GEMM Weight-Layout Calibration Probe for AMD Radeon 8060S (gfx1151).
//
// Uses explicit `global_load_b64 ... glc slc dlc` inline ISA to bypass L0/L1/GL2/MALL
// and directly measure UMC DRAM row-hit vs row-conflict (tRP + tRCD) latency!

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

typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

// Bypass L0 (glc) + L1/GL2 (slc) + MALL (dlc) on gfx1151!
static __device__ __forceinline__ uint64_t ld_bypass_u64(const uint64_t* ptr) {
    uint64_t val;
    asm volatile(
        "global_load_b64 %0, %1, off glc slc dlc\n\t"
        "s_waitcnt vmcnt(0)\n\t"
        : "=v"(val)
        : "v"(ptr)
        : "memory"
    );
    return val;
}

static __device__ __forceinline__ u32x4 ld_nt_u32x4(const u32x4* p) {
    return __builtin_nontemporal_load(p);
}

// 1. Two-address / K-address DRAM row-conflict pointer chase (bypasses all caches!)
__global__ void k_dram_bypass_pchase(const uint64_t* __restrict__ base, uint64_t* out, int steps) {
    uint64_t off = 0;
    for (int i = 0; i < steps; ++i) {
        off = ld_bypass_u64(base + off);
    }
    out[0] = off;
}

// 2. Pairwise Address-Bit XOR Bank/SubChannel Conflict Detector:
//    Chases 0 <-> delta where delta = off_bytes / 8.
//    High latency => SAME subchannel AND SAME bank, DIFFERENT DRAM row (row conflict: tRP+tRCD)!
//    Low  latency => SAME row (row hit) OR DIFFERENT bank/subchannel (open-page hit in both)!
__global__ void k_dram_pair_chase(const uint64_t* __restrict__ base, uint64_t delta_u64,
                                  uint64_t* out, int steps) {
    const uint64_t* p0 = base;
    const uint64_t* p1 = base + delta_u64;
    uint64_t acc = 0;
    for (int i = 0; i < steps; ++i) {
        // Use data dependency so the GPU cannot overlap the two loads!
        uint64_t v0 = ld_bypass_u64(p0 + (acc & 1ULL));
        uint64_t v1 = ld_bypass_u64(p1 + (v0 & 1ULL));
        acc = v1;
    }
    out[0] = acc;
}

// 3. Same-SubChannel Bank-Level Parallelism (BLP) & tRC Probe:
//    Single WG reads `n_streams` distinct rows spaced by `row_stride_vecs` (all inside sub-channel 0 or spread)
__global__ void k_dram_blp_bw(const u32x4* __restrict__ src, uint32_t* out,
                              size_t stride_vecs, size_t n_iters, size_t mask_vecs) {
    uint32_t wid = ((uint32_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t nw = ((uint32_t)gridDim.x * blockDim.x) >> 5;
    uint32_t lane = threadIdx.x & 31;
    uint32_t acc = 0;
    // All 32 lanes read contiguous 512 B (2 subchannels) OR lanes 0..15 read 256 B (1 subchannel)
    for (size_t i = wid; i < n_iters; i += nw) {
        size_t off = ((i * stride_vecs) & mask_vecs) + (lane & 15);
        u32x4 v = ld_nt_u32x4(src + off);
        acc ^= v[0] ^ v[1] ^ v[2] ^ v[3];
    }
    if (wid == 0 && lane == 0) out[0] = acc;
}

// 4. Qwen-Image-2.1 GEMM Weight-Tile Bandwidth Comparison:
//    Mode 0: Row-major [N=24576, K=4096], all WGs start at k=0 (standard GEMM -> 1/16 subch camping!)
//    Mode 1: Row-major [N=24576, K=4096], K-staggered start k0 = (kt + wg) % KT (breaks subch camping!)
//    Mode 2: Pre-packed tiled [N/128, K/64, 128, 64] contiguous per tile (100% 16/16 subchannels + open row!)
//    Mode 3: Pre-packed tiled [N/128, K/128, 128, 128] contiguous per tile
template <int MODE, bool USE_NT>
__global__ void k_gemm_weight_layout_bw(const u32x4* __restrict__ w, uint32_t* out,
                                        int N, int K, int reps) {
    const int wg = blockIdx.x; // 0 .. N/128 - 1 (= 192 WGs for N=24576)
    const int t = threadIdx.x; // 256 threads
    const int srow = t >> 2;   // 0..63
    const int sch = t & 3;     // 0..3 (64B = 4 x b128)
    const int KT = K / 64;
    const int ld_vecs = K / 16;
    uint32_t acc = 0;

    for (int r = 0; r < reps; ++r) {
        if constexpr (MODE == 0 || MODE == 1) {
            const int n0 = wg * 128;
            const int k_shift = (MODE == 1) ? ((wg * 4) % KT) : 0; // 4 * 64B = 256B = 1 subch shift per WG!
            for (int step = 0; step < KT; ++step) {
                int kt = step + k_shift;
                if (kt >= KT) kt -= KT;
                int k0_vecs = kt * 4;
                size_t off0 = (size_t)(n0 + srow) * ld_vecs + k0_vecs + sch;
                size_t off1 = (size_t)(n0 + srow + 64) * ld_vecs + k0_vecs + sch;
                u32x4 v0 = USE_NT ? ld_nt_u32x4(w + off0) : w[off0];
                u32x4 v1 = USE_NT ? ld_nt_u32x4(w + off1) : w[off1];
                acc ^= v0[0] ^ v1[0];
            }
        } else if constexpr (MODE == 2) {
            // Contiguous tile [N/128, K/64, 128*64 B] -> 512 vecs per (n_tile, k_tile)
            // Every 256 threads read 2 contiguous 4 KiB chunks (full 16 subchannels!)
            size_t tile_base = (size_t)wg * KT * 512ULL;
            for (int kt = 0; kt < KT; ++kt) {
                size_t off = tile_base + (size_t)kt * 512ULL + t;
                u32x4 v0 = USE_NT ? ld_nt_u32x4(w + off) : w[off];
                u32x4 v1 = USE_NT ? ld_nt_u32x4(w + off + 256) : w[off + 256];
                acc ^= v0[0] ^ v1[0];
            }
        } else if constexpr (MODE == 3) {
            // Contiguous [N/128, K/128, 128*128 B] -> 1024 vecs (16 KiB) per tile, 4 reads/thread
            const int KT128 = K / 128;
            size_t tile_base = (size_t)wg * KT128 * 1024ULL;
            for (int kt = 0; kt < KT128; ++kt) {
                size_t off = tile_base + (size_t)kt * 1024ULL + t;
                u32x4 v0 = USE_NT ? ld_nt_u32x4(w + off) : w[off];
                u32x4 v1 = USE_NT ? ld_nt_u32x4(w + off + 256) : w[off + 256];
                u32x4 v2 = USE_NT ? ld_nt_u32x4(w + off + 512) : w[off + 512];
                u32x4 v3 = USE_NT ? ld_nt_u32x4(w + off + 768) : w[off + 768];
                acc ^= v0[0] ^ v1[0] ^ v2[0] ^ v3[0];
            }
        }
    }
    if (wg == 0 && t == 0) out[0] = acc;
}

template <typename Fn>
double bench_ms(Fn fn, int warmup = 2, int reps = 7) {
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
    const size_t BYTES = 256ULL * 1024 * 1024; // 256 MiB
    uint64_t* d_buf = nullptr;
    uint64_t* d_out64 = nullptr;
    uint32_t* d_out32 = nullptr;
    HIP_CHECK(hipMalloc(&d_buf, BYTES));
    HIP_CHECK(hipMalloc(&d_out64, 256));
    HIP_CHECK(hipMalloc(&d_out32, 256));
    HIP_CHECK(hipMemset(d_buf, 0, BYTES));

    printf("==================================================================================\n");
    printf("LPDDR5X-8000 DRAM CONTROLLER BANK / ROW-BUFFER / XOR-HASH / GEMM LAYOUT PROBE\n");
    printf("==================================================================================\n\n");

    // 1. Single-bit pair latency sweep: 0 <-> (1 << b) with full cache bypass (glc slc dlc)
    printf("[1] Single-Bit Pair Latency 0 <-> 2^b (global_load_b64 glc slc dlc -> TRUE DRAM!)\n");
    printf("    LOW latency = Same Row OR Different Bank/SubCh | HIGH latency = SAME BANK ROW CONFLICT!\n");
    double bit_lat[28] = {};
    const int STEPS = 2000;
    for (int b = 7; b <= 26; ++b) {
        size_t delta_b = 1ULL << b;
        double ms = bench_ms([&]{ k_dram_pair_chase<<<1, 1>>>(d_buf, delta_b / 8, d_out64, STEPS); }, 1, 5);
        double ns = (ms * 1e6) / (STEPS * 2.0);
        bit_lat[b] = ns;
        printf("  bit %2d (2^%-2d = %9zu B) : %6.1f ns/load\n", b, b, delta_b, ns);
    }

    // 2. Pairwise 2-bit XOR conflict matrix for bits 8..24
    printf("\n[2] 2-Bit XOR Bank/SubCh Hash Detector: Latency (ns) of 0 <-> ((1<<a) ^ (1<<b))\n");
    printf("    If bit a and bit b are both LOW solo, but (a^b) is HIGH -> (bit a ^ bit b) hashes bank/subch!\n");
    printf("  a\\b |");
    for (int b = 8; b <= 22; ++b) printf("  b%02d", b);
    printf("\n  ----+");
    for (int b = 8; b <= 22; ++b) printf("-----");
    printf("\n");
    for (int a = 8; a <= 22; ++a) {
        printf("  a%02d |", a);
        for (int b = 8; b <= 22; ++b) {
            if (b <= a) { printf("    ."); continue; }
            size_t delta_b = (1ULL << a) ^ (1ULL << b);
            double ms = bench_ms([&]{ k_dram_pair_chase<<<1, 1>>>(d_buf, delta_b / 8, d_out64, 1000); }, 1, 3);
            double ns = (ms * 1e6) / 2000.0;
            printf(" %4.0f", ns);
        }
        printf("\n");
    }

    // 3. K-way ring latency at pure row-conflict bit (e.g., 2^16, 2^17, 2^18, 2^19, 2^20) vs 2^12 (4KB)
    printf("\n[3] K-Node Ring Latency (bypass glc slc dlc) across Key Strides\n");
    {
        uint64_t h_zero = 0;
        for (int b : {12, 13, 14, 15, 16, 17, 18, 19, 20}) {
            size_t sb = 1ULL << b;
            size_t su = sb / 8;
            printf("  Stride 2^%2d (%4zu KiB):", b, sb / 1024);
            for (int K : {2, 4, 8, 16, 32}) {
                if ((size_t)K * sb > BYTES) { printf("  K%2d=  -", K); continue; }
                for (int j = 0; j < K; ++j) {
                    uint64_t nxt = (uint64_t)((j + 1) % K) * su;
                    HIP_CHECK(hipMemcpy(d_buf + (size_t)j * su, &nxt, 8, hipMemcpyHostToDevice));
                }
                double ms = bench_ms([&]{ k_dram_bypass_pchase<<<1, 1>>>(d_buf, d_out64, 2000); }, 1, 5);
                double ns = (ms * 1e6) / 2000.0;
                printf("  K%2d=%5.1f", K, ns);
                for (int j = 0; j < K; ++j) {
                    HIP_CHECK(hipMemcpy(d_buf + (size_t)j * su, &h_zero, 8, hipMemcpyHostToDevice));
                }
            }
            printf(" ns\n");
        }
    }

    // 4. Qwen-Image-2.1 GEMM Weight-Tile DRAM Layout Shootout ([24576 x 4096] = 100.66 MB > 32 MiB MALL!)
    printf("\n[4] Qwen-Image-2.1 MLP gate_up [24576 x 4096] (100.7 MB) Weight-Loading DRAM Shootout\n");
    {
        HIP_CHECK(hipMemset(d_buf, 0x55, BYTES));
        const int N = 24576, K = 4096, reps = 4;
        const int grid = N / 128; // 192 WGs
        const double bytes = (double)N * K * reps;
        auto run_m = [&](const char* lbl, auto fn) {
            double ms = bench_ms(fn);
            printf("  %-48s : %6.3f ms | %6.1f GB/s\n", lbl, ms, (bytes / (ms * 1e-3)) / 1e9);
        };
        run_m("Mode 0: Row-major k0=0           (Temporal)", [&]{ k_gemm_weight_layout_bw<0, false><<<grid, 256>>>((const u32x4*)d_buf, d_out32, N, K, reps); });
        run_m("Mode 0: Row-major k0=0           (NT slc/dlc)", [&]{ k_gemm_weight_layout_bw<0, true><<<grid, 256>>>((const u32x4*)d_buf, d_out32, N, K, reps); });
        run_m("Mode 1: Row-major K-staggered    (Temporal)", [&]{ k_gemm_weight_layout_bw<1, false><<<grid, 256>>>((const u32x4*)d_buf, d_out32, N, K, reps); });
        run_m("Mode 1: Row-major K-staggered    (NT slc/dlc)", [&]{ k_gemm_weight_layout_bw<1, true><<<grid, 256>>>((const u32x4*)d_buf, d_out32, N, K, reps); });
        run_m("Mode 2: Packed [N/128,K/64,128,64] (Temporal)", [&]{ k_gemm_weight_layout_bw<2, false><<<grid, 256>>>((const u32x4*)d_buf, d_out32, N, K, reps); });
        run_m("Mode 2: Packed [N/128,K/64,128,64] (NT)", [&]{ k_gemm_weight_layout_bw<2, true><<<grid, 256>>>((const u32x4*)d_buf, d_out32, N, K, reps); });
        run_m("Mode 3: Packed [N/128,K/128,128,128] (Temporal)", [&]{ k_gemm_weight_layout_bw<3, false><<<grid, 256>>>((const u32x4*)d_buf, d_out32, N, K, reps); });
        run_m("Mode 3: Packed [N/128,K/128,128,128] (NT)", [&]{ k_gemm_weight_layout_bw<3, true><<<grid, 256>>>((const u32x4*)d_buf, d_out32, N, K, reps); });
    }

    HIP_CHECK(hipFree(d_buf)); HIP_CHECK(hipFree(d_out64)); HIP_CHECK(hipFree(d_out32));
    return 0;
}
