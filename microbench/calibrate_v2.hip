#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cmath>

#define HIP_CHECK(cmd) do { \
    hipError_t e = (cmd); \
    if (e != hipSuccess) { \
        fprintf(stderr, "HIP error %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(e)); \
        exit(1); \
    } \
} while(0)

typedef float    v8f32 __attribute__((ext_vector_type(8)));
typedef _Float16 v16f16 __attribute__((ext_vector_type(16)));
typedef short    v16i16 __attribute__((ext_vector_type(16)));
typedef int      v8i32 __attribute__((ext_vector_type(8)));
typedef int      v4i32 __attribute__((ext_vector_type(4)));
typedef int      v2i32 __attribute__((ext_vector_type(2)));

// 1. VOPD Dual-Issue FP32 FMA (independent VGPR pairs -> v_dual_fmac_f32!)
template<int ITERS>
__global__ void bench_valu_vopd_f32(float* out) {
    float a0 = 1.0001f + threadIdx.x * 1e-4f;
    float a1 = 1.0002f + threadIdx.x * 2e-4f;
    float b0 = 0.9999f - threadIdx.x * 1e-5f;
    float b1 = 0.9998f - threadIdx.x * 2e-5f;
    float c0 = 0.1f, c1 = 0.2f, c2 = 0.3f, c3 = 0.4f;
    float c4 = 0.5f, c5 = 0.6f, c6 = 0.7f, c7 = 0.8f;
    for (int it = 0; it < ITERS; ++it) {
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            c0 = __fmaf_rn(a0, b0, c0);
            c1 = __fmaf_rn(a1, b1, c1);
            c2 = __fmaf_rn(a0, b1, c2);
            c3 = __fmaf_rn(a1, b0, c3);
            c4 = __fmaf_rn(a0, b0, c4);
            c5 = __fmaf_rn(a1, b1, c5);
            c6 = __fmaf_rn(a0, b1, c6);
            c7 = __fmaf_rn(a1, b0, c7);
        }
    }
    if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = c0+c1+c2+c3+c4+c5+c6+c7;
}

// 2. True LDS Bandwidth (ds_load_b128 inside loop, no LICM!)
template<int STRIDE_F4, int ITERS>
__global__ void bench_lds_b128(float* out, int seed) {
    __shared__ float4 smem[1024]; // 16 KiB
    int tid = threadIdx.x;
    for (int i = tid; i < 1024; i += blockDim.x) {
        smem[i] = make_float4((float)(i + seed), (float)i+1, (float)i+2, (float)i+3);
    }
    __syncthreads();
    float4 acc = make_float4(0,0,0,0);
    int idx = (tid * STRIDE_F4) & 1023;
    for (int it = 0; it < ITERS; ++it) {
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            float4 v = smem[(idx + k * 32) & 1023];
            acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
        }
        idx = (idx + 17) & 1023; // changes every iter -> prevents LICM, preserves bank stride!
    }
    if (tid == 0 && blockIdx.x == 0) out[0] = acc.x + acc.y + acc.z + acc.w;
}

// 3. WMMA + LDS Overlap (Roofline Schedule Test: measure how much LDS can be hidden behind WMMA!)
//    16x16x16 FP16 WMMA needs 16*16*2 = 512 B of A + 512 B of B = 1024 B/tile (with 2x2 tiles -> 512 B/WMMA; 4x4 tiles -> 256 B/WMMA!)
template<int LDS_B128_PER_WMMA, int ITERS>
__global__ void bench_wmma_lds_overlap(float* out, int seed) {
    __shared__ float4 smem[1024];
    int tid = threadIdx.x;
    for (int i = tid; i < 1024; i += blockDim.x) {
        smem[i] = make_float4(0.01f, 0.01f, 0.01f, 0.01f);
    }
    __syncthreads();
    v16f16 a, b;
    #pragma unroll
    for (int i = 0; i < 16; ++i) { a[i] = (_Float16)0.01f; b[i] = (_Float16)0.01f; }
    v8f32 c[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) for (int i = 0; i < 8; ++i) c[k][i] = 0.0f;
    float4 lds_acc = make_float4(0,0,0,0);
    int idx = (tid + seed) & 1023;
    for (int it = 0; it < ITERS; ++it) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                c[k] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c[k]);
                #pragma unroll
                for (int l = 0; l < LDS_B128_PER_WMMA; ++l) {
                    float4 v = smem[(idx + l * 32 + k * 64 + r * 256) & 1023];
                    lds_acc.x += v.x;
                }
            }
        }
        idx = (idx + 17) & 1023;
        a[0] = (_Float16)(lds_acc.x * 1e-6f + 0.01f);
    }
    if (tid == 0 && blockIdx.x == 0) out[0] = c[0][0] + c[1][0] + c[2][0] + c[3][0] + lds_acc.x;
}

// 4. WMMA Dependency Hazard Test (D->C vs D->A)
template<int ITERS>
__global__ void bench_wmma_d_to_a_chain(float* out) {
    v16f16 a, b;
    #pragma unroll
    for (int i = 0; i < 16; ++i) { a[i] = (_Float16)0.01f; b[i] = (_Float16)0.01f; }
    v16f16 c;
    #pragma unroll
    for (int i = 0; i < 16; ++i) c[i] = (_Float16)0.01f;
    for (int it = 0; it < ITERS; ++it) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            c = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(c, b, c, false); // D -> A hazard!
        }
    }
    if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = (float)c[0];
}

template<typename LaunchFn>
double time_kernel_ms(LaunchFn fn, int warmup = 5, int reps = 20) {
    for (int i = 0; i < warmup; ++i) fn();
    HIP_CHECK(hipDeviceSynchronize());
    hipEvent_t start, stop;
    HIP_CHECK(hipEventCreate(&start));
    HIP_CHECK(hipEventCreate(&stop));
    std::vector<float> times(reps);
    for (int i = 0; i < reps; ++i) {
        HIP_CHECK(hipEventRecord(start));
        fn();
        HIP_CHECK(hipEventRecord(stop));
        HIP_CHECK(hipEventSynchronize(stop));
        HIP_CHECK(hipEventElapsedTime(&times[i], start, stop));
    }
    HIP_CHECK(hipEventDestroy(start));
    HIP_CHECK(hipEventDestroy(stop));
    std::sort(times.begin(), times.end());
    return (double)times[reps / 2];
}

int main() {
    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    int num_wgp = prop.multiProcessorCount; // HIP reports WGPs (20) on RDNA3.5!
    int num_cu = num_wgp * 2;               // 40 CUs
    int num_simd = num_wgp * 4;             // 80 SIMD32s
    const double REF_CLK = 2.90;
    const int GRID = num_wgp * 4;           // 80 blocks = 4 blocks/WGP
    const int BLOCK = 256;                  // 8 waves/block = 640 waves = 8 waves/SIMD32
    const double TOTAL_WAVES = (double)GRID * (BLOCK / 32);
    const int ITERS = 512;

    printf("=== RDNA 3.5 (%s) Corrected Topology Calibration ===\n", prop.gcnArchName);
    printf("WGPs: %d | CUs: %d | SIMD32s: %d | RefClk: %.2f GHz\n\n", num_wgp, num_cu, num_simd, REF_CLK);

    float* d_outf;
    HIP_CHECK(hipMalloc(&d_outf, 64));

    // 1. VOPD dual-issue
    {
        double ms = time_kernel_ms([&]{ bench_valu_vopd_f32<ITERS*8><<<GRID, BLOCK>>>(d_outf); });
        double flops = TOTAL_WAVES * 32.0 * (ITERS * 8.0) * 16.0 * 8.0 * 2.0;
        double tflops = flops / (ms * 1e-3) / 1e12;
        double insts = TOTAL_WAVES * (ITERS * 8.0) * 16.0 * 8.0;
        double cyc = (REF_CLK * 1e9) / (insts / (ms * 1e-3) / num_simd);
        printf("  VOPD v_dual_fmac_f32       : %7.3f ms | %6.2f TFLOP/s | %.3f cyc/fma/SIMD32\n", ms, tflops, cyc);
    }

    // 2. True LDS b128 bandwidth
    {
        double bytes = (double)GRID * BLOCK * 16.0 * 16.0 * (ITERS * 4.0);
        double ms1 = time_kernel_ms([&]{ bench_lds_b128<1, ITERS*4><<<GRID, BLOCK>>>(d_outf, 0); });
        double ms2 = time_kernel_ms([&]{ bench_lds_b128<2, ITERS*4><<<GRID, BLOCK>>>(d_outf, 0); });
        double ms4 = time_kernel_ms([&]{ bench_lds_b128<4, ITERS*4><<<GRID, BLOCK>>>(d_outf, 0); });
        printf("  LDS b128 stride=1 (0-conf) : %7.3f ms | %7.1f GB/s (%.1f B/cyc/WGP @ %.2fGHz)\n",
               ms1, bytes/(ms1*1e-3)/1e9, (bytes/(ms1*1e-3))/(num_wgp*REF_CLK*1e9), REF_CLK);
        printf("  LDS b128 stride=2 (2-way)  : %7.3f ms | %7.1f GB/s (%.1f B/cyc/WGP @ %.2fGHz)\n",
               ms2, bytes/(ms2*1e-3)/1e9, (bytes/(ms2*1e-3))/(num_wgp*REF_CLK*1e9), REF_CLK);
        printf("  LDS b128 stride=4 (4-way)  : %7.3f ms | %7.1f GB/s (%.1f B/cyc/WGP @ %.2fGHz)\n",
               ms4, bytes/(ms4*1e-3)/1e9, (bytes/(ms4*1e-3))/(num_wgp*REF_CLK*1e9), REF_CLK);
    }

    // 3. WMMA + LDS overlap (0, 1, 2, 4 ds_load_b128 per WMMA!)
    printf("\n--- WMMA + LDS Co-issue Overlap (4-acc FP16 WMMA + L x ds_load_b128 per WMMA) ---\n");
    auto test_ov = [&](int L, double ms) {
        double wmma_insts = TOTAL_WAVES * ITERS * 16.0;
        double tflops = wmma_insts * 8192.0 / (ms * 1e-3) / 1e12;
        double lds_gbs = (wmma_insts * L * 32.0 * 16.0) / (ms * 1e-3) / 1e9;
        printf("  L=%d ds_load_b128/WMMA (%4d B/wave/WMMA): %7.3f ms | %6.2f TFLOP/s | LDS=%6.1f GB/s\n",
               L, L * 32 * 16, ms, tflops, lds_gbs);
    };
    test_ov(0, time_kernel_ms([&]{ bench_wmma_lds_overlap<0, ITERS><<<GRID, BLOCK>>>(d_outf, 0); }));
    test_ov(1, time_kernel_ms([&]{ bench_wmma_lds_overlap<1, ITERS><<<GRID, BLOCK>>>(d_outf, 0); }));
    test_ov(2, time_kernel_ms([&]{ bench_wmma_lds_overlap<2, ITERS><<<GRID, BLOCK>>>(d_outf, 0); }));
    test_ov(4, time_kernel_ms([&]{ bench_wmma_lds_overlap<4, ITERS><<<GRID, BLOCK>>>(d_outf, 0); }));

    // 4. WMMA D->A chain (1 wave/SIMD = 80 blocks x 32 threads)
    {
        double ms = time_kernel_ms([&]{ bench_wmma_d_to_a_chain<ITERS*4><<<num_simd, 32>>>(d_outf); });
        double insts = (double)num_simd * ITERS * 4 * 8.0;
        double tflops = insts * 8192.0 / (ms * 1e-3) / 1e12;
        double cyc = (REF_CLK * 1e9) / (insts / (ms * 1e-3) / num_simd);
        printf("\n  WMMA D->A hazard [1w/SIMD] : %7.3f ms | %6.2f TFLOP/s | %.2f cyc/inst/SIMD32\n", ms, tflops, cyc);
    }

    HIP_CHECK(hipFree(d_outf));
    return 0;
}
