// Follow-up RDNA 3.5 (gfx1151) Decode Microbenchmarks:
// 1. Realistic-occupancy (1..4 w/SIMD) Lockstep vs SWPipe Compute-Overlap Roofline
// 2. True DRAM-resident Random-Row Burst Sweep (zero MALL reuse)
// 3. Bank/Channel Contention when multiple WGs hit same vs staggered DRAM channels
// 4. Concurrent SDMA (hipMemcpyAsync) vs GPU DRAM Streaming Contention

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <algorithm>

#define HIP_CHECK(cmd) do { \
    hipError_t _e = (cmd); \
    if (_e != hipSuccess) { \
        fprintf(stderr, "HIP error %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(_e)); \
        exit(1); \
    } \
} while (0)

typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

// 1. Realistic-Occupancy Compute-Overlap (Grid = 40 or 80, Block = 64 or 128)
//    Directly models real Decode GEMV (swpipe / mmvq) where each WG computes 1..4 rows.
template <int VALU_OPS, bool SWPIPE, int UNROLL>
__global__ void k_overlap_realistic(const u32x4* __restrict__ src, float* __restrict__ out, size_t n_vec) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float x0 = 1.0001f + (threadIdx.x & 31) * 1e-4f;
    float x1 = 0.9997f - (threadIdx.x & 31) * 1e-4f;

    auto body = [&](u32x4 v) {
        float f0 = __uint_as_float((v[0] & 0x007fffffu) | 0x3f800000u);
        float f1 = __uint_as_float((v[1] & 0x007fffffu) | 0x3f800000u);
        float f2 = __uint_as_float((v[2] & 0x007fffffu) | 0x3f800000u);
        float f3 = __uint_as_float((v[3] & 0x007fffffu) | 0x3f800000u);
        #pragma unroll
        for (int c = 0; c < VALU_OPS / 4; ++c) {
            a0 = __fmaf_rn(f0, x0, a0);
            a1 = __fmaf_rn(f1, x1, a1);
            a2 = __fmaf_rn(f2, x0, a2);
            a3 = __fmaf_rn(f3, x1, a3);
            f0 = __fmaf_rn(f0, 0.9999f, 0.0001f);
            f1 = __fmaf_rn(f1, 0.9998f, 0.0002f);
        }
        if constexpr (VALU_OPS == 0) {
            a0 += f0 + f1 + f2 + f3;
        }
    };

    if constexpr (!SWPIPE) {
        for (size_t i = tid; i + (UNROLL - 1) * stride < n_vec; i += stride * UNROLL) {
            u32x4 v[UNROLL];
            #pragma unroll
            for (int u = 0; u < UNROLL; ++u) v[u] = __builtin_nontemporal_load(src + i + (size_t)u * stride);
            #pragma unroll
            for (int u = 0; u < UNROLL; ++u) body(v[u]);
        }
    } else {
        if (tid + (UNROLL - 1) * stride < n_vec) {
            u32x4 cur[UNROLL];
            #pragma unroll
            for (int u = 0; u < UNROLL; ++u) cur[u] = __builtin_nontemporal_load(src + tid + (size_t)u * stride);
            for (size_t i = tid + stride * UNROLL; i + (UNROLL - 1) * stride < n_vec; i += stride * UNROLL) {
                u32x4 nxt[UNROLL];
                #pragma unroll
                for (int u = 0; u < UNROLL; ++u) nxt[u] = __builtin_nontemporal_load(src + i + (size_t)u * stride);
                #pragma unroll
                for (int u = 0; u < UNROLL; ++u) body(cur[u]);
                #pragma unroll
                for (int u = 0; u < UNROLL; ++u) cur[u] = nxt[u];
            }
            #pragma unroll
            for (int u = 0; u < UNROLL; ++u) body(cur[u]);
        }
    }
    if (tid == 0) out[0] = a0 + a1 + a2 + a3;
}

// 2. True Zero-Reuse Random-Row Burst Sweep over 256 MiB (exact permutation of blocks!)
//    Each block of BURST_BYTES is visited EXACTLY ONCE across the entire 256 MiB buffer!
template <int BURST_B128_PER_WAVE>
__global__ void k_perm_burst(
    const u32x4* __restrict__ src,
    const uint32_t* __restrict__ perm,
    uint32_t* __restrict__ out,
    uint32_t n_blocks)
{
    uint32_t wave_id = ((uint32_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t n_waves = ((uint32_t)gridDim.x * blockDim.x) >> 5;
    uint32_t lane = threadIdx.x & 31;
    uint32_t acc = 0;
    const size_t block_vecs = (size_t)BURST_B128_PER_WAVE * 32;
    for (uint32_t b = wave_id; b < n_blocks; b += n_waves) {
        size_t base = (size_t)perm[b] * block_vecs;
        #pragma unroll
        for (int k = 0; k < BURST_B128_PER_WAVE; ++k) {
            u32x4 v = __builtin_nontemporal_load(src + base + (size_t)k * 32 + lane);
            acc ^= v[0] ^ v[1] ^ v[2] ^ v[3];
        }
    }
    if (wave_id == 0 && lane == 0) out[0] = acc;
}

// 3. True Multi-WG Same-Channel vs Staggered-Channel Contention
//    Reads 256 MiB in 256B chunks; if BAD_ALIGN=true, all WGs step through addresses whose
//    bits [11:8] (sub-channel index!) are identical (0) on every step!
template <bool SAME_SUBCH>
__global__ void k_subch_contention(const u32x4* __restrict__ src, uint32_t* __restrict__ out, size_t n_chunks_4k) {
    // 1 chunk = 4096 B = 256 b128s (16 sub-channels x 256 B).
    // If SAME_SUBCH: each WG reads ONLY the first 256 B (sub-channel 0) of each 4096 B block -> 1/16 subchannels!
    // If !SAME_SUBCH: each WG reads ALL 16 sub-channels sequentially (contiguous 4096 B)!
    uint32_t wave_id = ((uint32_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t n_waves = ((uint32_t)gridDim.x * blockDim.x) >> 5;
    uint32_t lane = threadIdx.x & 31;
    uint32_t acc = 0;
    if constexpr (SAME_SUBCH) {
        // Each wave reads 16 b128s (256 B = sub-channel 0 only, lanes 0..15) across 16x more 4KB blocks!
        for (size_t c = wave_id; c < n_chunks_4k; c += n_waves) {
            size_t idx = c * 256 + (lane & 15);
            u32x4 v = __builtin_nontemporal_load(src + idx);
            acc ^= v[0] ^ v[1] ^ v[2] ^ v[3];
        }
    } else {
        // Same number of b128 loads per wave, but spread across all 16 sub-channels!
        for (size_t c = wave_id; c < n_chunks_4k; c += n_waves) {
            size_t subch = c & 15;
            size_t idx = c * 256 + subch * 16 + (lane & 15);
            u32x4 v = __builtin_nontemporal_load(src + idx);
            acc ^= v[0] ^ v[1] ^ v[2] ^ v[3];
        }
    }
    if (wave_id == 0 && lane == 0) out[0] = acc;
}

template <typename Fn>
double bench_ms(Fn fn, int warmup = 2, int reps = 9) {
    for (int i = 0; i < warmup; ++i) fn();
    HIP_CHECK(hipDeviceSynchronize());
    hipEvent_t s, e;
    HIP_CHECK(hipEventCreate(&s)); HIP_CHECK(hipEventCreate(&e));
    std::vector<float> t(reps);
    for (int i = 0; i < reps; ++i) {
        HIP_CHECK(hipEventRecord(s));
        fn();
        HIP_CHECK(hipEventRecord(e));
        HIP_CHECK(hipEventSynchronize(e));
        HIP_CHECK(hipEventElapsedTime(&t[i], s, e));
    }
    HIP_CHECK(hipEventDestroy(s)); HIP_CHECK(hipEventDestroy(e));
    std::sort(t.begin(), t.end());
    return (double)t[reps / 2];
}

int main() {
    const size_t BYTES = 256ULL * 1024 * 1024;
    const size_t NVEC = BYTES / 16;
    u32x4 *d_src = nullptr, *d_dst = nullptr, *h_pin = nullptr;
    uint32_t *d_outu = nullptr, *d_perm = nullptr;
    float *d_outf = nullptr;
    HIP_CHECK(hipMalloc(&d_src, BYTES));
    HIP_CHECK(hipMalloc(&d_dst, BYTES));
    HIP_CHECK(hipHostMalloc(&h_pin, 64ULL * 1024 * 1024, hipHostMallocDefault));
    HIP_CHECK(hipMalloc(&d_outu, 256));
    HIP_CHECK(hipMalloc(&d_outf, 256));
    HIP_CHECK(hipMemset(d_src, 0x55, BYTES));
    std::memset(h_pin, 0x11, 64ULL * 1024 * 1024);

    printf("--- 1. Realistic Decode-Occupancy Compute-Overlap (Grid=40 x 64t = 1w/SIMD, 256 MiB) ---\n");
    {
        auto test = [&](int ops, auto f_l1, auto f_s1, auto f_l2, auto f_s2) {
            double bw_l1 = (BYTES / (bench_ms(f_l1) * 1e-3)) / 1e9;
            double bw_s1 = (BYTES / (bench_ms(f_s1) * 1e-3)) / 1e9;
            double bw_l2 = (BYTES / (bench_ms(f_l2) * 1e-3)) / 1e9;
            double bw_s2 = (BYTES / (bench_ms(f_s2) * 1e-3)) / 1e9;
            printf("  VALU=%3d/16B | U=1 Lock: %5.1f vs SWP: %5.1f GB/s | U=2 Lock: %5.1f vs SWP: %5.1f GB/s\n",
                   ops, bw_l1, bw_s1, bw_l2, bw_s2);
        };
        test(  0, [&]{ k_overlap_realistic<  0, false, 1><<<40, 64>>>(d_src, d_outf, NVEC); },
                  [&]{ k_overlap_realistic<  0, true,  1><<<40, 64>>>(d_src, d_outf, NVEC); },
                  [&]{ k_overlap_realistic<  0, false, 2><<<40, 64>>>(d_src, d_outf, NVEC); },
                  [&]{ k_overlap_realistic<  0, true,  2><<<40, 64>>>(d_src, d_outf, NVEC); });
        test( 16, [&]{ k_overlap_realistic< 16, false, 1><<<40, 64>>>(d_src, d_outf, NVEC); },
                  [&]{ k_overlap_realistic< 16, true,  1><<<40, 64>>>(d_src, d_outf, NVEC); },
                  [&]{ k_overlap_realistic< 16, false, 2><<<40, 64>>>(d_src, d_outf, NVEC); },
                  [&]{ k_overlap_realistic< 16, true,  2><<<40, 64>>>(d_src, d_outf, NVEC); });
        test( 32, [&]{ k_overlap_realistic< 32, false, 1><<<40, 64>>>(d_src, d_outf, NVEC); },
                  [&]{ k_overlap_realistic< 32, true,  1><<<40, 64>>>(d_src, d_outf, NVEC); },
                  [&]{ k_overlap_realistic< 32, false, 2><<<40, 64>>>(d_src, d_outf, NVEC); },
                  [&]{ k_overlap_realistic< 32, true,  2><<<40, 64>>>(d_src, d_outf, NVEC); });
        test( 64, [&]{ k_overlap_realistic< 64, false, 1><<<40, 64>>>(d_src, d_outf, NVEC); },
                  [&]{ k_overlap_realistic< 64, true,  1><<<40, 64>>>(d_src, d_outf, NVEC); },
                  [&]{ k_overlap_realistic< 64, false, 2><<<40, 64>>>(d_src, d_outf, NVEC); },
                  [&]{ k_overlap_realistic< 64, true,  2><<<40, 64>>>(d_src, d_outf, NVEC); });
        test(128, [&]{ k_overlap_realistic<128, false, 1><<<40, 64>>>(d_src, d_outf, NVEC); },
                  [&]{ k_overlap_realistic<128, true,  1><<<40, 64>>>(d_src, d_outf, NVEC); },
                  [&]{ k_overlap_realistic<128, false, 2><<<40, 64>>>(d_src, d_outf, NVEC); },
                  [&]{ k_overlap_realistic<128, true,  2><<<40, 64>>>(d_src, d_outf, NVEC); });
    }

    printf("\n--- 2. True Zero-Reuse Random-Row Burst Sweep (Full 256 MiB Random Permutation) ---\n");
    {
        auto run_perm = [&](const char* lbl, int burst_b128, auto launch_fn) {
            uint32_t n_blocks = (uint32_t)(NVEC / (burst_b128 * 32));
            std::vector<uint32_t> h_perm(n_blocks);
            for (uint32_t i = 0; i < n_blocks; ++i) h_perm[i] = i;
            uint32_t rng = 0x12345678u;
            for (uint32_t i = n_blocks - 1; i > 0; --i) {
                rng = rng * 1664525u + 1013904223u;
                std::swap(h_perm[i], h_perm[rng % (i + 1)]);
            }
            HIP_CHECK(hipMalloc(&d_perm, n_blocks * sizeof(uint32_t)));
            HIP_CHECK(hipMemcpy(d_perm, h_perm.data(), n_blocks * sizeof(uint32_t), hipMemcpyHostToDevice));
            double ms = bench_ms([&]{ launch_fn(d_perm, n_blocks); }, 2, 7);
            // Total bytes read = BYTES (payload) + n_blocks*4 (perm index)
            printf("  %-30s (n=%6u) : %6.3f ms | %6.1f GB/s\n",
                   lbl, n_blocks, ms, (BYTES / (ms * 1e-3)) / 1e9);
            HIP_CHECK(hipFree(d_perm));
        };
        run_perm("Random Burst =   512 B/wave",  1, [&](uint32_t* p, uint32_t n){ k_perm_burst< 1><<<160, 256>>>(d_src, p, d_outu, n); });
        run_perm("Random Burst =  1024 B/wave",  2, [&](uint32_t* p, uint32_t n){ k_perm_burst< 2><<<160, 256>>>(d_src, p, d_outu, n); });
        run_perm("Random Burst =  2048 B/wave",  4, [&](uint32_t* p, uint32_t n){ k_perm_burst< 4><<<160, 256>>>(d_src, p, d_outu, n); });
        run_perm("Random Burst =  4096 B/wave",  8, [&](uint32_t* p, uint32_t n){ k_perm_burst< 8><<<160, 256>>>(d_src, p, d_outu, n); });
        run_perm("Random Burst =  8192 B/wave", 16, [&](uint32_t* p, uint32_t n){ k_perm_burst<16><<<160, 256>>>(d_src, p, d_outu, n); });
        run_perm("Random Burst = 16384 B/wave", 32, [&](uint32_t* p, uint32_t n){ k_perm_burst<32><<<160, 256>>>(d_src, p, d_outu, n); });
        run_perm("Random Burst = 65536 B/wave",128, [&](uint32_t* p, uint32_t n){ k_perm_burst<128><<<160, 256>>>(d_src, p, d_outu, n); });
    }

    printf("\n--- 3. Sub-Channel Bank Aliasing Proof (16 MiB payload across 65536 x 4KB pages) ---\n");
    {
        size_t n_chunks = BYTES / 4096; // 65536 chunks, each wave reads 256 B -> 16 MiB total payload
        double pay = (double)n_chunks * 256.0;
        double ms_bad  = bench_ms([&]{ k_subch_contention<true><<<160, 256>>>(d_src, d_outu, n_chunks); });
        double ms_good = bench_ms([&]{ k_subch_contention<false><<<160, 256>>>(d_src, d_outu, n_chunks); });
        printf("  All WGs hit Sub-Channel 0 only (stride=4KB) : %6.3f ms | %6.1f GB/s\n", ms_bad,  (pay/(ms_bad*1e-3))/1e9);
        printf("  Staggered across all 16 Sub-Channels        : %6.3f ms | %6.1f GB/s (%.2fx faster!)\n",
               ms_good, (pay/(ms_good*1e-3))/1e9, ms_bad / ms_good);
    }

    printf("\n--- 4. Concurrent SDMA (H2D 64 MiB) + GPU DRAM Stream (256 MiB) Contention ---\n");
    {
        hipStream_t st1, st2;
        HIP_CHECK(hipStreamCreate(&st1)); HIP_CHECK(hipStreamCreate(&st2));
        double ms_gpu_solo = bench_ms([&]{ k_overlap_realistic<0, true, 2><<<160, 256, 0, st1>>>(d_src, d_outf, NVEC); HIP_CHECK(hipStreamSynchronize(st1)); });
        double ms_dma_solo = bench_ms([&]{ HIP_CHECK(hipMemcpyAsync(d_dst, h_pin, 64ULL*1024*1024, hipMemcpyHostToDevice, st2)); HIP_CHECK(hipStreamSynchronize(st2)); });
        double ms_both = bench_ms([&]{
            k_overlap_realistic<0, true, 2><<<160, 256, 0, st1>>>(d_src, d_outf, NVEC);
            HIP_CHECK(hipMemcpyAsync(d_dst, h_pin, 64ULL*1024*1024, hipMemcpyHostToDevice, st2));
            HIP_CHECK(hipStreamSynchronize(st1));
            HIP_CHECK(hipStreamSynchronize(st2));
        });
        printf("  GPU 256M solo: %.3f ms (%.1f GB/s) | SDMA 64M H2D solo: %.3f ms (%.1f GB/s) | Concurrent: %.3f ms (vs serial %.3f ms, overlap=%.0f%%)\n",
               ms_gpu_solo, (BYTES/(ms_gpu_solo*1e-3))/1e9,
               ms_dma_solo, (64e6/(ms_dma_solo*1e-3))/1e9,
               ms_both, ms_gpu_solo + ms_dma_solo,
               100.0 * (ms_gpu_solo + ms_dma_solo - ms_both) / ms_dma_solo);
        HIP_CHECK(hipStreamDestroy(st1)); HIP_CHECK(hipStreamDestroy(st2));
    }

    HIP_CHECK(hipFree(d_src)); HIP_CHECK(hipFree(d_dst));
    HIP_CHECK(hipHostFree(h_pin));
    HIP_CHECK(hipFree(d_outu)); HIP_CHECK(hipFree(d_outf));
    return 0;
}
