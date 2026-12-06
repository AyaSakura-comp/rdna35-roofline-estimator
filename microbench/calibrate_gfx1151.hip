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

// RDNA3.5 (gfx1151) WMMA builtins (Wave32)
typedef float    v8f32 __attribute__((ext_vector_type(8)));
typedef _Float16 v16f16 __attribute__((ext_vector_type(16)));
typedef short    v16i16 __attribute__((ext_vector_type(16))); // bf16 bits
typedef int      v8i32 __attribute__((ext_vector_type(8)));
typedef int      v4i32 __attribute__((ext_vector_type(4)));
typedef int      v2i32 __attribute__((ext_vector_type(2)));

// -----------------------------------------------------------------------------
// 1. WMMA Peak Throughput Kernels (N_ACC independent accumulators, unrolled)
//    16x16x16 WMMA = 2 * 16 * 16 * 16 = 8192 ops/instruction (per Wave32)
// -----------------------------------------------------------------------------
template<int N_ACC, int ITERS>
__global__ void bench_wmma_f32_f16(float* out) {
    v16f16 a, b;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        a[i] = (_Float16)(0.01f * (float)((threadIdx.x + i) & 7));
        b[i] = (_Float16)(0.01f * (float)((threadIdx.x + i + 3) & 7));
    }
    v8f32 c[N_ACC];
    #pragma unroll
    for (int k = 0; k < N_ACC; ++k) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) c[k][i] = (float)k * 0.001f;
    }
    for (int it = 0; it < ITERS; ++it) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            #pragma unroll
            for (int k = 0; k < N_ACC; ++k) {
                c[k] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c[k]);
            }
        }
        // Prevent dead-code / constant folding without stalling pipeline
        a[0] = (_Float16)(c[0][0] * 1e-6f + 0.01f);
    }
    float s = 0.0f;
    #pragma unroll
    for (int k = 0; k < N_ACC; ++k) s += c[k][0];
    if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = s;
}

template<int N_ACC, int ITERS>
__global__ void bench_wmma_f32_bf16(float* out) {
    v16i16 a, b;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        a[i] = (short)(0x3c00 + ((threadIdx.x + i) & 7));
        b[i] = (short)(0x3c00 + ((threadIdx.x + i + 3) & 7));
    }
    v8f32 c[N_ACC];
    #pragma unroll
    for (int k = 0; k < N_ACC; ++k) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) c[k][i] = (float)k * 0.001f;
    }
    for (int it = 0; it < ITERS; ++it) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            #pragma unroll
            for (int k = 0; k < N_ACC; ++k) {
                c[k] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c[k]);
            }
        }
        a[0] = (short)((int)(c[0][0] * 1e-6f) + 0x3c00);
    }
    float s = 0.0f;
    #pragma unroll
    for (int k = 0; k < N_ACC; ++k) s += c[k][0];
    if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = s;
}

template<int N_ACC, int ITERS>
__global__ void bench_wmma_f16_f16(float* out) {
    v16f16 a, b;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        a[i] = (_Float16)(0.01f);
        b[i] = (_Float16)(0.01f);
    }
    v16f16 c[N_ACC];
    #pragma unroll
    for (int k = 0; k < N_ACC; ++k) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) c[k][i] = (_Float16)(0.001f * k);
    }
    for (int it = 0; it < ITERS; ++it) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            #pragma unroll
            for (int k = 0; k < N_ACC; ++k) {
                c[k] = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a, b, c[k], false);
            }
        }
        a[0] = c[0][0] * (_Float16)1e-4f + (_Float16)0.01f;
    }
    float s = 0.0f;
    #pragma unroll
    for (int k = 0; k < N_ACC; ++k) s += (float)c[k][0];
    if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = s;
}

template<int N_ACC, int ITERS>
__global__ void bench_wmma_i32_iu8(int* out) {
    v4i32 a, b;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        a[i] = 0x01020304 + (int)threadIdx.x + i;
        b[i] = 0x04030201 + (int)threadIdx.x + i;
    }
    v8i32 c[N_ACC];
    #pragma unroll
    for (int k = 0; k < N_ACC; ++k) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) c[k][i] = k;
    }
    for (int it = 0; it < ITERS; ++it) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            #pragma unroll
            for (int k = 0; k < N_ACC; ++k) {
                c[k] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c[k], false);
            }
        }
        a[0] ^= (c[0][0] & 1);
    }
    int s = 0;
    #pragma unroll
    for (int k = 0; k < N_ACC; ++k) s += c[k][0];
    if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = s;
}

template<int N_ACC, int ITERS>
__global__ void bench_wmma_i32_iu4(int* out) {
    v2i32 a, b;
    a[0] = 0x12345678 + (int)threadIdx.x;
    a[1] = 0x23456789 + (int)threadIdx.x;
    b[0] = 0x11223344 + (int)threadIdx.x;
    b[1] = 0x22334455 + (int)threadIdx.x;
    v8i32 c[N_ACC];
    #pragma unroll
    for (int k = 0; k < N_ACC; ++k) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) c[k][i] = k;
    }
    for (int it = 0; it < ITERS; ++it) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            #pragma unroll
            for (int k = 0; k < N_ACC; ++k) {
                c[k] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a, true, b, c[k], false);
            }
        }
        a[0] ^= (c[0][0] & 1);
    }
    int s = 0;
    #pragma unroll
    for (int k = 0; k < N_ACC; ++k) s += c[k][0];
    if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = s;
}

// -----------------------------------------------------------------------------
// 2. VALU FP32 FMA (VOPD dual-issue capable) & dot4 INT8 (what mmq.cu uses)
// -----------------------------------------------------------------------------
template<int ITERS>
__global__ void bench_valu_fma_f32(float* out) {
    float a0 = 1.0001f + threadIdx.x * 1e-4f, b0 = 0.9999f;
    float c0 = 0.1f, c1 = 0.2f, c2 = 0.3f, c3 = 0.4f;
    float c4 = 0.5f, c5 = 0.6f, c6 = 0.7f, c7 = 0.8f;
    for (int it = 0; it < ITERS; ++it) {
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            c0 = __fmaf_rn(a0, b0, c0);
            c1 = __fmaf_rn(a0, b0, c1);
            c2 = __fmaf_rn(a0, b0, c2);
            c3 = __fmaf_rn(a0, b0, c3);
            c4 = __fmaf_rn(a0, b0, c4);
            c5 = __fmaf_rn(a0, b0, c5);
            c6 = __fmaf_rn(a0, b0, c6);
            c7 = __fmaf_rn(a0, b0, c7);
        }
    }
    if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = c0+c1+c2+c3+c4+c5+c6+c7;
}

template<int ITERS>
__global__ void bench_valu_dot4_i8(int* out) {
    int a = 0x01020304 + threadIdx.x;
    int b = 0x04030201 + threadIdx.x;
    int c0=1, c1=2, c2=3, c3=4, c4=5, c5=6, c6=7, c7=8;
    for (int it = 0; it < ITERS; ++it) {
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            c0 = __builtin_amdgcn_sudot4(true, a, true, b, c0, false);
            c1 = __builtin_amdgcn_sudot4(true, a, true, b, c1, false);
            c2 = __builtin_amdgcn_sudot4(true, a, true, b, c2, false);
            c3 = __builtin_amdgcn_sudot4(true, a, true, b, c3, false);
            c4 = __builtin_amdgcn_sudot4(true, a, true, b, c4, false);
            c5 = __builtin_amdgcn_sudot4(true, a, true, b, c5, false);
            c6 = __builtin_amdgcn_sudot4(true, a, true, b, c6, false);
            c7 = __builtin_amdgcn_sudot4(true, a, true, b, c7, false);
        }
        a ^= (c0 & 1);
    }
    if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = c0+c1+c2+c3+c4+c5+c6+c7;
}

// -----------------------------------------------------------------------------
// 3. LDS Bandwidth (ds_load_b128, conflict-free vs 2-way conflict)
// -----------------------------------------------------------------------------
template<int STRIDE_F4, int ITERS>
__global__ void bench_lds_b128(float* out) {
    __shared__ float4 smem[1024]; // 16 KiB
    int tid = threadIdx.x;
    for (int i = tid; i < 1024; i += blockDim.x) {
        smem[i] = make_float4((float)i, (float)i+1, (float)i+2, (float)i+3);
    }
    __syncthreads();
    float4 acc = make_float4(0,0,0,0);
    int idx0 = (tid * STRIDE_F4) & 1023;
    for (int it = 0; it < ITERS; ++it) {
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            int idx = (idx0 + k * 32) & 1023;
            float4 v = smem[idx];
            acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
        }
    }
    if (tid == 0 && blockIdx.x == 0) out[0] = acc.x + acc.y + acc.z + acc.w;
}

// -----------------------------------------------------------------------------
// 4. Memory Hierarchy Bandwidth (Read-only & Copy across working-set sizes)
//    Note: for L0/L1/L2/MALL working sets, repeat loop inside kernel to avoid launch overhead
// -----------------------------------------------------------------------------
__global__ void bench_mem_read(const float4* __restrict__ src, float* __restrict__ out, size_t n_f4, int repeats) {
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    float4 acc0 = make_float4(0,0,0,0);
    float4 acc1 = make_float4(0,0,0,0);
    size_t mask = n_f4 - 1; // n_f4 is power of 2
    for (int r = 0; r < repeats; ++r) {
        for (size_t i = tid; i < n_f4; i += stride * 2) {
            float4 v0 = src[i & mask];
            float4 v1 = src[(i + stride) & mask];
            acc0.x += v0.x; acc0.y += v0.y; acc0.z += v0.z; acc0.w += v0.w;
            acc1.x += v1.x; acc1.y += v1.y; acc1.z += v1.z; acc1.w += v1.w;
        }
    }
    if (tid == 0) out[0] = acc0.x + acc0.y + acc0.z + acc0.w + acc1.x + acc1.y + acc1.z + acc1.w;
}

__global__ void bench_mem_copy(const float4* __restrict__ src, float4* __restrict__ dst, size_t n_f4) {
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = tid; i < n_f4; i += stride) {
        dst[i] = src[i];
    }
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
    int num_cu = prop.multiProcessorCount;
    int num_simd = num_cu * 2; // RDNA3.5: 2 SIMD32 per CU (4 per WGP)
    printf("=== RDNA 3.5 (%s) Silicon Ceiling Calibration ===\n", prop.gcnArchName);
    printf("Device: %s | CUs: %d | WGPs: %d | SIMD32s: %d | WarpSize: %d | ClockProp: %.2f GHz | LDS/CU(WGP): %zu B\n",
           prop.name, num_cu, num_cu / 2, num_simd, prop.warpSize, prop.clockRate / 1e6, prop.sharedMemPerBlock);

    float* d_outf; int* d_outi;
    HIP_CHECK(hipMalloc(&d_outf, 64));
    HIP_CHECK(hipMalloc(&d_outi, 64));

    // Launch enough waves to saturate all 80 SIMD32s: e.g., 40*4 = 160 blocks * 256 threads = 1280 wave32 (16 waves/SIMD32)
    // Also test 80 blocks * 256 threads = 640 wave32 (8 waves/SIMD32)
    const int GRID = num_cu * 4;     // 160 blocks
    const int BLOCK = 256;           // 8 waves/block -> 1280 waves total
    const double TOTAL_WAVES = (double)GRID * (BLOCK / 32);
    const int ITERS = 512;

    auto report_wmma = [&](const char* name, int n_acc, double ms, double clk_ghz) {
        double total_insts = TOTAL_WAVES * ITERS * 8.0 * n_acc;
        double total_ops   = total_insts * 8192.0; // 2 * 16 * 16 * 16
        double tflops      = total_ops / (ms * 1e-3) / 1e12;
        double insts_per_sec_per_simd = total_insts / (ms * 1e-3) / num_simd;
        double cyc_per_inst_per_simd  = (clk_ghz * 1e9) / insts_per_sec_per_simd;
        printf("  %-28s [acc=%d]: %7.3f ms | %6.2f TFLOP/s (TOP/s) | %.2f cyc/inst/SIMD32 @ %.2fGHz\n",
               name, n_acc, ms, tflops, cyc_per_inst_per_simd, clk_ghz);
    };

    const double REF_CLK = 2.90;
    printf("\n--- 1. WMMA Throughput & Pipeline Saturation (Grid=%d, Block=%d, Waves=%.0f) ---\n", GRID, BLOCK, TOTAL_WAVES);
    report_wmma("v_wmma_f32_16x16x16_f16", 1, time_kernel_ms([&]{ bench_wmma_f32_f16<1, ITERS><<<GRID, BLOCK>>>(d_outf); }), REF_CLK);
    report_wmma("v_wmma_f32_16x16x16_f16", 2, time_kernel_ms([&]{ bench_wmma_f32_f16<2, ITERS><<<GRID, BLOCK>>>(d_outf); }), REF_CLK);
    report_wmma("v_wmma_f32_16x16x16_f16", 4, time_kernel_ms([&]{ bench_wmma_f32_f16<4, ITERS><<<GRID, BLOCK>>>(d_outf); }), REF_CLK);
    report_wmma("v_wmma_f32_16x16x16_f16", 8, time_kernel_ms([&]{ bench_wmma_f32_f16<8, ITERS><<<GRID, BLOCK>>>(d_outf); }), REF_CLK);

    report_wmma("v_wmma_f32_16x16x16_bf16", 4, time_kernel_ms([&]{ bench_wmma_f32_bf16<4, ITERS><<<GRID, BLOCK>>>(d_outf); }), REF_CLK);
    report_wmma("v_wmma_f16_16x16x16_f16",  4, time_kernel_ms([&]{ bench_wmma_f16_f16<4, ITERS><<<GRID, BLOCK>>>(d_outf); }), REF_CLK);

    report_wmma("v_wmma_i32_16x16x16_iu8",  1, time_kernel_ms([&]{ bench_wmma_i32_iu8<1, ITERS><<<GRID, BLOCK>>>(d_outi); }), REF_CLK);
    report_wmma("v_wmma_i32_16x16x16_iu8",  4, time_kernel_ms([&]{ bench_wmma_i32_iu8<4, ITERS><<<GRID, BLOCK>>>(d_outi); }), REF_CLK);
    report_wmma("v_wmma_i32_16x16x16_iu8",  8, time_kernel_ms([&]{ bench_wmma_i32_iu8<8, ITERS><<<GRID, BLOCK>>>(d_outi); }), REF_CLK);

    report_wmma("v_wmma_i32_16x16x16_iu4",  4, time_kernel_ms([&]{ bench_wmma_i32_iu4<4, ITERS><<<GRID, BLOCK>>>(d_outi); }), REF_CLK);
    report_wmma("v_wmma_i32_16x16x16_iu4",  8, time_kernel_ms([&]{ bench_wmma_i32_iu4<8, ITERS><<<GRID, BLOCK>>>(d_outi); }), REF_CLK);

    // Also test WMMA with low occupancy (1 wave/SIMD32 = 80 blocks * 32 threads) to see single-wave latency/ILP!
    printf("\n--- 1b. WMMA Single-Wave-per-SIMD32 (80 blocks x 32 threads) — ILP Saturation ---\n");
    const int G1 = num_simd, B1 = 32;
    auto report_1w = [&](const char* name, int n_acc, double ms) {
        double total_insts = (double)G1 * ITERS * 4 * 8.0 * n_acc;
        double tflops = total_insts * 8192.0 / (ms * 1e-3) / 1e12;
        double cyc = (REF_CLK * 1e9) / (total_insts / (ms * 1e-3) / num_simd);
        printf("  %-28s [1w/SIMD, acc=%d]: %7.3f ms | %6.2f TFLOP/s | %.2f cyc/inst/SIMD32\n", name, n_acc, ms, tflops, cyc);
    };
    report_1w("v_wmma_f32_16x16x16_f16", 1, time_kernel_ms([&]{ bench_wmma_f32_f16<1, ITERS*4><<<G1, B1>>>(d_outf); }));
    report_1w("v_wmma_f32_16x16x16_f16", 2, time_kernel_ms([&]{ bench_wmma_f32_f16<2, ITERS*4><<<G1, B1>>>(d_outf); }));
    report_1w("v_wmma_f32_16x16x16_f16", 4, time_kernel_ms([&]{ bench_wmma_f32_f16<4, ITERS*4><<<G1, B1>>>(d_outf); }));
    report_1w("v_wmma_i32_16x16x16_iu8", 1, time_kernel_ms([&]{ bench_wmma_i32_iu8<1, ITERS*4><<<G1, B1>>>(d_outi); }));
    report_1w("v_wmma_i32_16x16x16_iu8", 4, time_kernel_ms([&]{ bench_wmma_i32_iu8<4, ITERS*4><<<G1, B1>>>(d_outi); }));

    printf("\n--- 2. VALU (FP32 FMA / VOPD) & sdot4 (mmq.cu path) ---\n");
    {
        double ms = time_kernel_ms([&]{ bench_valu_fma_f32<ITERS*8><<<GRID, BLOCK>>>(d_outf); });
        // 8 FMAs * 16 unroll * (ITERS*8) per lane * 32 lanes * TOTAL_WAVES * 2 flops/FMA
        double flops = TOTAL_WAVES * 32.0 * (ITERS * 8.0) * 16.0 * 8.0 * 2.0;
        double tflops = flops / (ms * 1e-3) / 1e12;
        double insts = TOTAL_WAVES * (ITERS * 8.0) * 16.0 * 8.0;
        double cyc_per_fma = (REF_CLK * 1e9) / (insts / (ms * 1e-3) / num_simd);
        printf("  %-28s: %7.3f ms | %6.2f TFLOP/s | %.3f cyc/fma/SIMD32 (<1.0 = VOPD dual-issue!)\n",
               "v_fma_f32 / VOPD", ms, tflops, cyc_per_fma);
    }
    {
        double ms = time_kernel_ms([&]{ bench_valu_dot4_i8<ITERS*8><<<GRID, BLOCK>>>(d_outi); });
        // 1 sdot4 = 8 ops (4 mul + 4 add) per lane * 32 lanes = 256 ops/wave-inst
        double ops = TOTAL_WAVES * 32.0 * (ITERS * 8.0) * 16.0 * 8.0 * 8.0;
        double tops = ops / (ms * 1e-3) / 1e12;
        double insts = TOTAL_WAVES * (ITERS * 8.0) * 16.0 * 8.0;
        double cyc_per_dot4 = (REF_CLK * 1e9) / (insts / (ms * 1e-3) / num_simd);
        printf("  %-28s: %7.3f ms | %6.2f TOP/s   | %.3f cyc/sdot4/SIMD32\n",
               "v_dot4_i32_i8 (mmq VALU)", ms, tops, cyc_per_dot4);
    }

    printf("\n--- 3. LDS Bandwidth (ds_load_b128, 16 KiB/WG) ---\n");
    {
        // 160 blocks * 256 threads * 16 loads * 16 B * ITERS*4
        double bytes = (double)GRID * BLOCK * 16.0 * 16.0 * (ITERS * 4.0);
        double ms1 = time_kernel_ms([&]{ bench_lds_b128<1, ITERS*4><<<GRID, BLOCK>>>(d_outf); });
        double ms2 = time_kernel_ms([&]{ bench_lds_b128<2, ITERS*4><<<GRID, BLOCK>>>(d_outf); });
        printf("  %-28s: %7.3f ms | %7.1f GB/s (%.1f B/cyc/WGP @ %.2fGHz)\n",
               "LDS b128 stride=1 (0-conf)", ms1, bytes / (ms1*1e-3) / 1e9,
               (bytes / (ms1*1e-3)) / (20.0 * REF_CLK * 1e9), REF_CLK);
        printf("  %-28s: %7.3f ms | %7.1f GB/s (%.1f B/cyc/WGP @ %.2fGHz)\n",
               "LDS b128 stride=2 (2-way)",  ms2, bytes / (ms2*1e-3) / 1e9,
               (bytes / (ms2*1e-3)) / (20.0 * REF_CLK * 1e9), REF_CLK);
    }

    printf("\n--- 4. Memory Hierarchy Bandwidth Sweep (L1 -> L2 2MiB -> MALL 32MiB -> DRAM) ---\n");
    size_t max_bytes = 256ULL * 1024 * 1024;
    float4 *d_src, *d_dst;
    HIP_CHECK(hipMalloc(&d_src, max_bytes));
    HIP_CHECK(hipMalloc(&d_dst, max_bytes));
    HIP_CHECK(hipMemset(d_src, 1, max_bytes));
    HIP_CHECK(hipMemset(d_dst, 0, max_bytes));

    struct MemCase { const char* label; size_t bytes; int repeats; };
    MemCase cases[] = {
        {"L0/L1 (64 KiB)",      64ULL*1024,          4096},
        {"L1/L2 (512 KiB)",     512ULL*1024,         1024},
        {"L2    (1 MiB)",       1ULL*1024*1024,       512},
        {"L2+   (2 MiB)",       2ULL*1024*1024,       256},
        {"MALL  (8 MiB)",       8ULL*1024*1024,        64},
        {"MALL  (16 MiB)",      16ULL*1024*1024,       32},
        {"MALL+ (32 MiB)",      32ULL*1024*1024,       16},
        {"DRAM  (128 MiB)",     128ULL*1024*1024,       4},
        {"DRAM  (256 MiB)",     256ULL*1024*1024,       2},
    };
    for (auto& c : cases) {
        size_t n_f4 = c.bytes / 16;
        int g = (c.bytes <= 2*1024*1024) ? (num_cu * 4) : (num_cu * 16);
        double ms = time_kernel_ms([&]{ bench_mem_read<<<g, 256>>>(d_src, d_outf, n_f4, c.repeats); }, 3, 11);
        double total_bytes = (double)c.bytes * c.repeats;
        printf("  READ %-18s: %7.3f ms | %7.1f GB/s\n", c.label, ms, total_bytes / (ms * 1e-3) / 1e9);
    }
    {
        size_t n_f4 = max_bytes / 16;
        double ms = time_kernel_ms([&]{ bench_mem_copy<<<num_cu * 32, 256>>>(d_src, d_dst, n_f4); }, 3, 11);
        double total_bytes = (double)max_bytes * 2.0; // read + write
        printf("  COPY DRAM (256 MiB R+W): %7.3f ms | %7.1f GB/s\n", ms, total_bytes / (ms * 1e-3) / 1e9);
    }

    HIP_CHECK(hipFree(d_src));
    HIP_CHECK(hipFree(d_dst));
    HIP_CHECK(hipFree(d_outf));
    HIP_CHECK(hipFree(d_outi));
    return 0;
}
