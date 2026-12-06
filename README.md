# RDNA 3.5 (`gfx1151`) Microarchitectural Roofline & Instruction-Scheduling Estimator

A silicon-calibrated microarchitectural roofline model, cycle-level GEMM instruction-scheduling simulator, `rocprofv3` kernel-trace auditor, and HIP hardware-calibration microbenchmark suite for **AMD RDNA 3.5 (`gfx1151` / Radeon 8060S Strix Halo)**.

Built to diagnose and optimize LLM prefill and decode kernels on Strix Halo unified memory — driving real-world **Qwen4-35B-A3B 21K Prefill** in [`llama.cpp`](https://github.com/AyaSakura-comp/llama.cpp/tree/perf/gfx1151-qwen4-opt) from **`1,870.4 tok/s`** to **`2,877.8 tok/s`** (**+53.9%**, peak `2,887.2 tok/s`) with **`SPILL = 0`** across all 156 device kernels and bit-exact WikiText2 PPL parity (`6.6119`).

---

## Features

- **Hardware-Calibrated RDNA 3.5 Model (`RDNA35Arch`)**: Combines official RDNA 3.5 ISA parameters (`20 WGPs / 40 CUs / 80 SIMD32s`, `Feature1_5xVGPRs` 192 KiB/SIMD32, 128 KiB LDS/WGP, 32 MiB MALL) with direct silicon ceilings measured on AMD Radeon 8060S.
- **Instruction-Scheduling & Software-Pipelining Simulator (`--schedule-study`, `--simulate`)**: Models VGPR occupancy cliffs, LDS double-buffering, `ds_load_b128`-per-WMMA co-issue derating, dequant/rescale VALU cycles, barrier overhead, scratch spills, MALL vs DRAM bandwidth, and predicted sustained TFLOP/s for arbitrary GEMM tiles.
- **`rocprofv3` Trace Roofline Auditor (`--db`)**: Parses real `rocprofv3 --kernel-trace --output-format rocpd` SQLite databases, maps kernel families against analytical compute/memory floors, flags register spills and occupancy limiters, and exports JSON snapshots.
- **Before/After Snapshot Diff (`--compare`)**: Compares any two exported roofline JSON snapshots side-by-side (works out of the box on the bundled Qwen4-35B-A3B 21K examples with zero dependencies).
- **HIP Silicon Calibration Microbenchmarks (`microbench/`)**: Reproducible HIP benchmarks measuring peak WMMA (`f16`, `bf16`, `iu8`, `iu4`), VOPD dual-issue, `v_dot4_i32_i8`, conflict-free vs bank-conflicted LDS bandwidth, the **WMMA + LDS co-issue derating curve**, L1/L2/MALL/DRAM memory hierarchy sweep, and the `gfx1151` APU GTT `unsafeAtomicAdd` hardware errata.

---

## Measured Silicon Ceilings (AMD Radeon 8060S / `gfx1151` Strix Halo)

| Subsystem | Metric | Measured / ISA Value | Kernel Scheduling Implication |
|---|---|---:|---|
| **Compute Topology** | WGPs / CUs / SIMD32s | `20` / `40` / `80` (Wave32) | Launch grids as multiples of `20` WGs (ideally `40` WGs = `2 WGs/WGP`) to avoid tail waves. |
| **VGPR File (`Feature1_5x`)** | Capacity / Granularity / Cap | `192 KiB/SIMD32` (`1,536` slots, gran=`24`, max=`256`) | Occupancy cliffs: `<=96:16w`, `<=120:12w`, `<=144:10w`, `<=168:9w`, `<=192:8w`, `<=216:7w`, `<=240:6w`, `<=256:5w`. |
| **LDS** | Capacity / Cap / Bandwidth | `128 KiB/WGP` (`64 KiB/WG` max, `2×32` banks) / **`9,878 GB/s`** | `<= 64 KiB/WG` enables `2 WGs/WGP` (`4w/SIMD32` for 8-wave blocks). |
| **WMMA Compute Roofs** | `f16` / `bf16` / `iu8` / `iu4` | **`54.06`** / **`54.53`** / **`55.14`** / **`109.32` TF/s (TOP/s)** | FP16 and BF16 WMMA match IU8 peak without paying per-K32 accumulator rescale overhead. |
| **VALU Roofs** | `v_dot4` / `v_fmac_f32` / VOPD dual | **`29.06 TOP/s`** / **`14.38 TF/s`** / **`27.50 TF/s`** | Prefer packed FP16 (`v_perm_b32` + `v_pk_add/mul/fma_f16`) over scalar `f32` dequant chains. |
| **Memory Hierarchy** | L2 (`2 MiB`) / MALL (`32 MiB`) / DRAM-R / DRAM-RW | **`6,117`** / **`978.6`** / **`232.1`** / **`213.3 GB/s`** | **MALL is `4.6×` faster than LPDDR5X DRAM** — strip-tile active working sets `< 28 MiB` and mark streaming DRAM I/O non-temporal (`slc dlc`). |
| **FP16 WMMA Ridge Points** | DRAM / MALL / L2 / LDS | **`232.9`** / **`55.2`** / **`8.8`** / **`5.5 FLOP/B`** | Small-M/N GEMMs become DRAM-bound unless activations stay MALL-resident. |
| **APU GTT FP32 Atomics** | `unsafeAtomicAdd` (`global_atomic_add_f32`) | **VRAM-only; silently drops 100% on `hipHostMalloc` / `hipMallocManaged`** | Never rely on `unsafeAtomicAdd` on Strix Halo GTT/fine-grained pages; use deterministic compact or Split-K reductions. |

### Measured WMMA + LDS Co-Issue Curve (`calibrate_v2.hip`)

| `ds_load_b128` per WMMA | Measured `v_wmma_f16` | % of Peak | Register Blocking Equivalent |
|---:|---:|---:|---|
| `0.0` (register-only) | `54.06 TF/s` | `100.0%` | Peak theoretical WMMA ceiling |
| **`1.0`** | **`48.06 TF/s`** | **`88.9%`** | **`4×4` tile/wave sweet spot** |
| `2.0` | `42.27 TF/s` | `78.2%` | `2×2` tile/wave (good when DRAM/VGPR-constrained) |
| `4.0` | `39.51 TF/s` | `73.1%` | `1×1` tile/wave (LDS-issue limited) |

---

## RDNA 3.5 Instruction-Scheduling Playbook

1. **Avoid the LLVM `uint4` (`HIP_vector_base`) SROA Bug**: On ROCm Clang, `uint4` conditional software-pipeline prefetches can lower to `alloca` + `PromoteAllocaToLDS`, adding `+8 KiB` LDS, `32–48 B` register spills, and premature `s_waitcnt vmcnt` stalls. Use native `typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));` for zero spills and true DRAM/WMMA overlap.
2. **Protect In-Order `vmcnt` Windows**: Issuing small `global_load_b32` metadata loads after wide `global_load_b128` tile prefetches forces `s_waitcnt vmcnt(0)` before compute can start. Reorder small index/mask loads ahead of DRAM tile fetches.
3. **Native Packed FP16 Dequantization**: Construct biased FP16 pairs with `v_perm_b32` (`0x64006400U`) + `v_pk_add_f16` + `v_pk_mul/fma_f16` to cut dequant VALU instructions and lower VGPR pressure below occupancy cliffs.
4. **MALL Strip-Tiling + Non-Temporal (`slc dlc`) Streaming**: Keep hot intermediate tensors under ~28 MiB in the 32 MiB MALL while streaming read-once / write-once DRAM tensors via `__builtin_nontemporal_load` / `__builtin_nontemporal_store`.
5. **Deterministic Split-K Instead of GTT Atomics**: Pad low-WG shapes up to `40` WGs (`2 WGs/WGP`) using deterministic Split-K + tiny F32 reduction kernel rather than `unsafeAtomicAdd`.

---

## Quick Start

Requires only **Python 3.8+** (standard library only) for the estimator and snapshot comparator.

### 1. Hardware Summary & Built-In GEMM Schedule Study

```bash
python3 rdna35_roofline_estimator.py --schedule-study
```

### 2. Simulate a Custom RDNA 3.5 GEMM Schedule

```bash
python3 rdna35_roofline_estimator.py --simulate \
  --name "Custom Q4_K 64x128x64" \
  --tile 64x128x64 --waves 2x4 --dtype f16 \
  --wbytes 0.5625 --abytes 2.0 --double-buf --dequant-valu 55
```

### 3. Compare Bundled Real-Silicon Roofline Snapshots (Baseline → Phase 2)

```bash
python3 rdna35_roofline_estimator.py --compare \
  examples/qwen4_21k_baseline_3050cc8.json \
  examples/qwen4_21k_phase2_283d59a.json
```

### 4. Audit Your Own `rocprofv3` Trace

Capture a trace with `rocprofv3`:

```bash
rocprofv3 --kernel-trace --output-format rocpd -d ./trace_out -o run1 -- <your_binary> ...
```

Then run the roofline auditor:

```bash
python3 rdna35_roofline_estimator.py \
  --db ./trace_out/run1_results.db \
  --slice auto \
  --tokens 21151 \
  --json-out ./run1_roofline.json
```

### 5. Run the HIP Silicon Calibration Suite on Strix Halo

```bash
make -C microbench ROCM_PATH=/opt/rocm ARCH=gfx1151 run
```

---

## Real-World Case Study: Qwen4-35B-A3B 21K Prefill (`llama.cpp`)

Using this estimator and HIP kernel optimizations on [`AyaSakura-comp/llama.cpp` (`perf/gfx1151-qwen4-opt`)](https://github.com/AyaSakura-comp/llama.cpp/tree/perf/gfx1151-qwen4-opt), real unprofiled end-to-end `llama-server` 21,151-token Prefill (interleaved cold-restart A/B on AMD Radeon 8060S, UD-Q4_K_M + MXFP4 decode-shadow + MTP):

| Milestone | Commit | 21K Steady Prefill | Cold Run-1 Prefill | `rocprofv3` GPU Busy (21K) | 8-Chunk WikiText2 PPL | Kernel Spills |
|---|---|---:|---:|---:|---:|---:|
| **Baseline** | `3050cc8` | `1,870.4 tok/s` (`11,308.5 ms`) | `1,807.7 tok/s` | `11,283.7 ms` | `6.6119` | `> 0` |
| **Phase 1** | `74196f8` | `2,584.8 tok/s` (`8,182.8 ms`, `+38.2%`) | `2,491.2 tok/s` | `8,190.4 ms` | `6.6106` | `0` |
| **Phase 2** | `283d59a` | **`2,877.8 tok/s`** (`7,349.8 ms`, **`+53.9%`**, peak `2,887.2`) | **`2,750.4 tok/s`** | **`7,476.9 ms`** | **`6.6119`** (100% bit-exact) | **`0` / 156** |

Raw JSON snapshots and interleaved A/B measurements are included under [`examples/`](examples/).

---

## Repository Layout

```text
.
├── rdna35_roofline_estimator.py   # Roofline model, schedule simulator, rocprofv3 auditor, JSON comparator
├── microbench/
│   ├── Makefile                   # Build & run targets for ROCm hipcc (gfx1151)
│   ├── calibrate_gfx1151.hip      # WMMA/VALU/LDS/L2/MALL/DRAM silicon ceiling benchmarks
│   ├── calibrate_v2.hip           # VOPD dual-issue, WMMA+LDS co-issue curve, D->A hazard test
│   └── test_gtt_atomics.hip       # gfx1151 APU GTT unsafeAtomicAdd silent-drop reproducer
├── examples/
│   ├── qwen4_21k_baseline_3050cc8.json
│   ├── qwen4_21k_phase1_74196f8.json
│   ├── qwen4_21k_phase2_283d59a.json
│   └── ab_p1_vs_p2_21k.json
└── LICENSE
```

## License

MIT
