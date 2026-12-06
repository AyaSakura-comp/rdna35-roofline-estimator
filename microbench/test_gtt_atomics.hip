// Reproducer for AMD gfx1151 (Strix Halo APU) FP32 atomicAdd behavior across
// VRAM (hipMalloc), pinned host GTT (hipHostMalloc), and managed (hipMallocManaged).
// On gfx1151, global_atomic_add_f32 (unsafeAtomicAdd / agent-scope fetch_add)
// succeeds on hipMalloc VRAM but silently drops 100% of updates on GTT/fine-grained pages.

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>

#define HIP_CHECK(cmd) do { \
    hipError_t e = (cmd); \
    if (e != hipSuccess) { \
        fprintf(stderr, "HIP error %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(e)); \
        exit(1); \
    } \
} while (0)

__global__ void k_unsafe(float *out, int n, int iters) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int idx = tid % n;
    for (int i = 0; i < iters; ++i) {
        unsafeAtomicAdd(&out[idx], 1.0f);
    }
}

__global__ void k_atomic_add(float *out, int n, int iters) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int idx = tid % n;
    for (int i = 0; i < iters; ++i) {
        atomicAdd(&out[idx], 1.0f);
    }
}

__global__ void k_hip_agent(float *out, int n, int iters) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int idx = tid % n;
    for (int i = 0; i < iters; ++i) {
        __hip_atomic_fetch_add(&out[idx], 1.0f, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
}

void test_mem(const char *mname, float *d_out, int n) {
    const int blocks = 1024, threads = 256, iters = 16;
    const double expected = (double)(blocks * threads / n) * iters;
    std::vector<float> h_out(n);
    auto run = [&](const char *name, auto kernel) {
        HIP_CHECK(hipMemset(d_out, 0, n * sizeof(float)));
        kernel<<<blocks, threads>>>(d_out, n, iters);
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipMemcpy(h_out.data(), d_out, n * sizeof(float), hipMemcpyDeviceToHost));
        double mn = 1e30, mx = -1e30, sum = 0;
        int wrong = 0;
        for (int i = 0; i < n; ++i) {
            mn = fmin(mn, (double)h_out[i]);
            mx = fmax(mx, (double)h_out[i]);
            sum += h_out[i];
            if (h_out[i] != (float)expected) wrong++;
        }
        printf("%-12s %-14s expected=%.1f min=%.1f max=%.1f avg=%.2f wrong=%d/%d\n",
               mname, name, expected, mn, mx, sum / n, wrong, n);
    };
    run("unsafeAtomic", k_unsafe);
    run("atomicAdd", k_atomic_add);
    run("hipAgentAdd", k_hip_agent);
}

int main() {
    const int n = 2048;
    float *p_dev = nullptr, *p_host = nullptr, *p_mgd = nullptr;
    HIP_CHECK(hipMalloc(&p_dev, n * sizeof(float)));
    HIP_CHECK(hipHostMalloc(&p_host, n * sizeof(float), hipHostMallocDefault));
    HIP_CHECK(hipMallocManaged(&p_mgd, n * sizeof(float)));
    test_mem("hipMalloc", p_dev, n);
    test_mem("hipHostMal", p_host, n);
    test_mem("hipManaged", p_mgd, n);
    HIP_CHECK(hipFree(p_dev));
    HIP_CHECK(hipHostFree(p_host));
    HIP_CHECK(hipFree(p_mgd));
    return 0;
}
