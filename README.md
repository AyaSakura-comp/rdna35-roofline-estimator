# RDNA 3.5 (`gfx1151`) Microarchitectural Roofline, Memory-Subsystem & Instruction-Scheduling Estimator

A silicon-calibrated microarchitectural roofline model, cycle-level GEMM & memory-bound compute-overlap simulator, `rocprofv3` kernel-trace auditor, and HIP hardware-calibration microbenchmark suite for **AMD RDNA 3.5 (`gfx1151` / Radeon 8060S Strix Halo)**.

Built to diagnose and optimize **both LLM Prefill and Memory-Bound Decode** on Strix Halo unified LPDDR5X memory — driving real-world **Qwen4-35B-A3B** in [`llama.cpp`](https://github.com/AyaSakura-comp/llama.cpp/tree/perf/gfx1151-qwen4-opt):

- **21K Prefill**: **`1,870.4 tok/s` → `2,914.2 tok/s`** (**+55.8%**, peak `2,917.3 tok/s`)
- **20K Warm-KV Pure Decode (`M=1`, No-MTP, 1024-tok)**: **`58.39 tok/s` → `64.00 tok/s`** (**+9.61%**, `17.11 → 15.61 ms/step`)
- **20K Warm-KV Production MTP (`draft-n-max 2`, 1024-tok)**: **`26.98 → 24.44 ms/step`** (**+10.42%** step speedup; `95.74 → 99.20 tok/s` @ 1024t, `83.07 → 104.38 tok/s` @ 512t)
- **Correctness & Hygiene**: **`SPILL = 0`** across all 458 device kernels, bit-exact 8-chunk WikiText2 PPL parity (`6.6119`), and 100% bit-exact repeat determinism.

---

## Features

- **Hardware-Calibrated RDNA 3.5 Model (`RDNA35Arch`)**: Combines official RDNA 3.5 ISA parameters (`20 WGPs / 40 CUs / 80 SIMD32s`, `Feature1_5xVGPRs` 192 KiB/SIMD32, 128 KiB LDS/WGP, 32 MiB MALL) with direct silicon ceilings measured on AMD Radeon 8060S.
- **Prefill GEMM Instruction-Scheduling Simulator (`--schedule-study`, `--simulate`)**: Models VGPR occupancy cliffs, LDS double-buffering, `ds_load_b128`-per-WMMA co-issue derating, dequant/rescale VALU cycles, barrier overhead, scratch spills, MALL vs DRAM bandwidth, and predicted sustained TFLOP/s for arbitrary GEMM tiles.
- **Decode Memory-Bound + Compute-Overlap Roofline Simulator (`--decode-study`)**: Models Little's Law MLP saturation (`160–320 KiB` in-flight knee), LPDDR5X `16 × 256 B` sub-channel / bank aliasing (`4,096 B` alias period, `7.00×` contention penalty), random-row burst length knee (`512 B → 4 KiB`), 32 MiB MALL non-temporal (`slc dlc`) retention vs dirty-MALL writeback deferral, SDMA DMA contention (`16%` overlap), kernel launch floor (`1.74 µs`), and lockstep vs 2-stage SW-pipelined VALU-under-DRAM compute overlap (`AI <= 32 FLOP/B`).
- **`rocprofv3` Trace Roofline Auditor (`--db` for Prefill, `--decode-db [--mtp]` for Decode)**: Parses real `rocprofv3 --kernel-trace --output-format rocpd` SQLite databases, maps kernel families against analytical compute/memory floors, tracks launch-gap floors, flags register spills and occupancy limiters, and exports JSON snapshots.
- **Before/After Snapshot Diff (`--compare`)**: Compares any two exported Prefill or Decode roofline JSON snapshots side-by-side (works out of the box on the bundled Qwen4-35B-A3B 21K Prefill and 20K Decode examples with zero external dependencies).
- **HIP Silicon Calibration Microbenchmarks (`microbench/`)**: Reproducible HIP benchmarks measuring peak WMMA (`f16`, `bf16`, `iu8`, `iu4`), VOPD dual-issue, `v_dot4_i32_i8`, LDS bandwidth & WMMA+LDS co-issue derating, pointer-chase cache/DRAM latencies, MLP saturation, sub-channel/bank stride aliasing, random-row burst sweeps, 32 MiB MALL `NT` retention, UMA/SDMA DMA contention, launch/HIP-graph floors, compute-overlap rooflines, and the `gfx1151` APU GTT `unsafeAtomicAdd` hardware errata.

---

## Measured Silicon Ceilings (AMD Radeon 8060S / `gfx1151` Strix Halo)

### 1. Compute & Cache Hierarchy (`calibrate_gfx1151.hip`, `calibrate_v2.hip`)

| Subsystem | Metric | Measured / ISA Value | Kernel Scheduling Implication |
|---|---|---:|---|
| **Compute Topology** | WGPs / CUs / SIMD32s | `20` / `40` / `80` (Wave32) | Launch grids as multiples of `20` WGs (ideally `40` WGs = `2 WGs/WGP`) to avoid tail waves. |
| **VGPR File (`Feature1_5x`)** | Capacity / Granularity / Cap | `192 KiB/SIMD32` (`1,536` slots, gran=`24`, max=`256`) | Occupancy cliffs: `<=96:16w`, `<=120:12w`, `<=144:10w`, `<=168:9w`, `<=192:8w`, `<=216:7w`, `<=240:6w`, `<=256:5w`. |
| **LDS** | Capacity / Cap / Bandwidth | `128 KiB/WGP` (`64 KiB/WG` max, `2×32` banks) / **`9,878 GB/s`** | `<= 64 KiB/WG` enables `2 WGs/WGP` (`4w/SIMD32` for 8-wave blocks). |
| **WMMA Compute Roofs** | `f16` / `bf16` / `iu8` / `iu4` | **`54.06`** / **`54.53`** / **`55.14`** / **`109.32` TF/s (TOP/s)** | FP16 and BF16 WMMA match IU8 peak without paying per-K32 accumulator rescale overhead. |
| **VALU Roofs** | `v_dot4` / `v_fmac_f32` / VOPD dual | **`29.06 TOP/s`** / **`14.38 TF/s`** / **`27.50 TF/s`** | Prefer packed FP16 (`v_perm_b32` + `v_pk_add/mul/fma_f16`) over scalar `f32` dequant chains. |
| **Memory Hierarchy** | L2 (`2 MiB`) / MALL (`32 MiB`) / DRAM-R / DRAM-W / 1R:1W | **`6,117`** / **`978.6`** / **`242.8`** / **`216.6`** / **`215.4 GB/s`** | **MALL is `4.0×` faster than LPDDR5X DRAM** — keep reusable state/experts `< 28 MiB` and mark streaming DRAM I/O non-temporal (`slc dlc`). |
| **APU GTT FP32 Atomics** | `unsafeAtomicAdd` (`global_atomic_add_f32`) | **VRAM-only; silently drops 100% on `hipHostMalloc` / `hipMallocManaged`** | Never rely on `unsafeAtomicAdd` on Strix Halo GTT/fine-grained pages; use deterministic compact or Split-K reductions. |

### 2. Decode Memory-Subsystem, Sub-Channel & Compute-Overlap Physics (`calibrate_decode_mem.hip`, `calibrate_decode_mem_v2.hip`)

| Subsystem | Measurement | Silicon Value | Direct Decode Optimization Impact |
|---|---|---:|---|
| **Pointer-Chase Latency** | L0 / L1 / L2 / MALL(16M) / DRAM(64M) / DRAM(128M,4KB) | **`15.4`** / **`41.6`** / **`79.0`** / **`143.1`** / **`274.7`** (`797 cyc`) / **`531.1 ns`** | `274.7 ns` round-trip demands high Memory-Level Parallelism (Little's Law) to saturate LPDDR5X. |
| **LPDDR5X Sub-Channels** | Cache line / Sub-channel width / Alias period | **`128 B`** line / **`16 × 256 B`** sub-channels (**`4,096 B`** period) | Single-subchannel striding (`stride = 4096 B`) collapses bandwidth **`7.00×`** (`103.8 → 14.8 GB/s`); `2048 B` stride hits only `2/16` sub-channels (`~30 GB/s` cap). |
| **Random-Row Burst Knee** | `512 B` / `1 KiB` / `2 KiB` / **`4 KiB`** per wave (256 MiB random) | `155.6` / `165.8` / `183.3` / **`237.2 GB/s (98% peak)`** | Keep sparse KV/expert row fetches coalesced to `>= 4 KiB` contiguous bursts when possible. |
| **MLP Saturation Knee** | In-flight bytes (`b128 NT`, 256 MiB DRAM) | `40 KiB: 70.9` / `80 KiB: 141.6` / **`160 KiB: 234.8 (97%)`** / **`320 KiB: 242.8 GB/s (100%)`** | Launch `>= 40` WGs (`>= 160 KiB` in-flight); over-unrolling `U=4` at `Grid>=40` degrades to `216–221 GB/s`. |
| **32 MiB MALL Retention** | `24 MiB` hot buffer after `128 MiB` stream | Direct: **`848.6`** / After Default: **`220.3`** / After **`NT (slc dlc)`**: **`830.6 GB/s (97.9%)`** | **Full-line** `NT (slc dlc)` preserves 97.9% of MALL bandwidth; partial-line NT still allocates 128 B lines and evicts MALL. |
| **Compute-Overlap Roofline** | `VALU FMAs / 16 B` (256 MiB DRAM, `2-stg SWPipe` vs `Lockstep`) | `AI <= 32 FLOP/B` (`256 FMA/16B`): **`239.4 GB/s`** (SWP) vs `223.0 GB/s` (Lockstep); `AI=64`: `149.1 GB/s` (VALU-bound) | At realistic decode occupancy (`1w/SIMD`, `U=2`), 2-stage SW-pipelining improves effective DRAM BW by **`+6% to +11%`** across `AI = 2..16 FLOP/B`. |
| **SDMA & UMA Contention** | `hipMemcpyAsync` D2D (`16M`/`64M`) / H2D (`64M`) / Concurrent overlap | D2D: `674` / `215 GB/s` · H2D: `68–88 GB/s` (`5 µs` floor) · **Concurrent overlap = `16%`** | Never overlap CPU/SDMA host transfers with DRAM-bound decode kernels; both contend on the same LPDDR5X fabric. |
| **Kernel Launch Floor** | Empty stream dispatch vs HIP Graph replay (1,000 nodes) | **`1.74 µs/dispatch`** vs **`1.76 µs/node`** | Eliminate small glue launches via kernel fusion (`-98 to -116` dispatches/step directly saves `~0.20–0.34 ms/step`). |

### 3. Measured WMMA + LDS Co-Issue Curve (`calibrate_v2.hip`)

| `ds_load_b128` per WMMA | Measured `v_wmma_f16` | % of Peak | Register Blocking Equivalent |
|---:|---:|---:|---|
| `0.0` (register-only) | `54.06 TF/s` | `100.0%` | Peak theoretical WMMA ceiling |
| **`1.0`** | **`48.06 TF/s`** | **`88.9%`** | **`4×4` tile/wave sweet spot** |
| `2.0` | `42.27 TF/s` | `78.2%` | `2×2` tile/wave (good when DRAM/VGPR-constrained) |
| `4.0` | `39.51 TF/s` | `73.1%` | `1×1` tile/wave (LDS-issue limited) |

---

## RDNA 3.5 Optimization Playbook (Prefill + Decode)

1. **Avoid the LLVM `uint4` (`HIP_vector_base`) SROA Bug**: On ROCm Clang, `uint4` conditional software-pipeline prefetches can lower to `alloca` + `PromoteAllocaToLDS`, adding `+8 KiB` LDS and register spills. Use native `typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));` (and `aligned(1)` vector/scalar types for unaligned quantized `NT` loads) for `SPILL = 0` and clean `global_load_b64/b128 slc dlc`.
2. **Eliminate LPDDR5X Sub-Channel Aliasing**: With `16 × 256 B` sub-channels (`4,096 B` alias period), strided reads with power-of-two strides like `2,048 B` hit only `2/16` sub-channels (`30.4 GB/s` ceiling). Repack pooled/indexed caches into SoA planes + invertible residue-packed bijections to restore 16/16 sub-channel parallelism (`5.78×` speedup on Qwen4 Lightning Indexer: `557 → 96 µs`).
3. **Full-Line `NT (slc dlc)` + Eliminate Dirty-MALL Writeback Deferral**:
   - Mark read-once cold weights with **full-line** `NT (slc dlc)` (both quant headers/scales and payloads) via `if constexpr (NT)`. Leaving headers temporal still allocates full 128 B cache lines in MALL.
   - Mark streaming read-modify-write state larger than 32 MiB MALL (e.g., 62.9 MiB GDN recurrent state) with **NT load + NT store**; temporal writes absorb into MALL and defer dirty DRAM writebacks onto the next temporal reader (`MoE Gate+Up`), adding `+0.26 ms` of read-to-write turnaround stalls.
   - Keep active `MoE Gate+Up` weights **temporal** so token-to-token active-expert reuse hits the clean 32 MiB MALL.
4. **Stay in the MLP & 2-Stage SW-Pipeline Sweet Spot**: Keep `>= 40` WGs (`>= 160 KiB` in-flight) for DRAM saturation, use 2-stage SW-pipelining (`U=2`) rather than over-unrolling (`U=4` or upfront 4-stream bursts), and note `nsm` reports `20` WGPs (not `40` CUs) on `gfx1151` when sizing split-K attention grids.
5. **Protect In-Order `vmcnt` Windows & Fuse Micro-Kernels**: Reorder small metadata loads ahead of wide DRAM tile prefetches, use packed FP16 dequant (`v_perm_b32` + `v_pk_add/mul/fma_f16`), use deterministic Split-K instead of GTT atomics, and fuse small residual/norm/quant glue kernels to cut the `1.74 µs/dispatch` launch floor.

---

## Quick Start

Requires only **Python 3.8+** (standard library only) for the estimator and snapshot comparator.

### 1. Prefill GEMM Schedule Study & Custom Simulation

```bash
python3 rdna35_roofline_estimator.py --schedule-study

python3 rdna35_roofline_estimator.py --simulate \
  --name "Custom Q4_K 64x128x64" \
  --tile 64x128x64 --waves 2x4 --dtype f16 \
  --wbytes 0.5625 --abytes 2.0 --double-buf --dequant-valu 55
```

### 2. Decode Memory-Bound + Compute-Overlap Roofline Study

```bash
python3 rdna35_roofline_estimator.py --decode-study
```

### 3. Compare Bundled Real-Silicon Roofline Snapshots (Prefill & Decode)

```bash
# 21K Prefill: Baseline (3050cc8) -> Phase 2 (283d59a)
python3 rdna35_roofline_estimator.py --compare \
  examples/qwen4_21k_baseline_3050cc8.json \
  examples/qwen4_21k_phase2_283d59a.json

# 20K Warm-KV Decode (Pure No-MTP M=1): Baseline (bf8b431) -> Optimized (5737cbc)
python3 rdna35_roofline_estimator.py --compare \
  examples/qwen4_20k_decode_nomtp_base_bf8b431.json \
  examples/qwen4_20k_decode_nomtp_opt_5737cbc.json

# 20K Warm-KV Decode (MTP draft-n-max 2): Baseline (bf8b431) -> Optimized (5737cbc)
python3 rdna35_roofline_estimator.py --compare \
  examples/qwen4_20k_decode_mtp_base_bf8b431.json \
  examples/qwen4_20k_decode_mtp_opt_5737cbc.json
```

### 4. Audit Your Own `rocprofv3` Trace (Prefill or Decode)

```bash
rocprofv3 --kernel-trace --output-format rocpd -d ./trace_out -o run1 -- <your_binary> ...

# Prefill trace audit
python3 rdna35_roofline_estimator.py \
  --db ./trace_out/run1_results.db --slice auto --tokens 21151 --json-out ./prefill.json

# Decode trace audit (add --mtp for speculative MTP verification)
python3 rdna35_roofline_estimator.py \
  --decode-db ./trace_out/run1_results.db --mtp --json-out ./decode_mtp.json
```

### 5. Run the HIP Silicon Calibration Suite on Strix Halo

```bash
# Run both prefill compute/LDS and decode memory/overlap calibration suites
make -C microbench ROCM_PATH=/opt/rocm ARCH=gfx1151 run
```

---

## Real-World Case Studies: Qwen4-35B-A3B (`llama.cpp` on Radeon 8060S)

All measurements below are real unprofiled end-to-end `llama-server` interleaved cold-restart A/B medians on AMD Radeon 8060S (`gfx1151`, ROCm 7.14.0, UD-Q4_K_M + MXFP4 decode-shadow + FlashHead):

### A. 21K Prefill Progression (`perf/gfx1151-qwen4-opt`)

| Milestone | Commit | 21K Steady Prefill | Cold Run-1 Prefill | 8-Chunk WikiText2 PPL | Kernel Spills |
|---|---|---:|---:|---:|---:|
| **Baseline** | `3050cc8` | `1,870.4 tok/s` (`11,308.5 ms`) | `1,807.7 tok/s` | `6.6119` | `> 0` |
| **Phase 1 (Prefill)** | `74196f8` | `2,584.8 tok/s` (`8,182.8 ms`, `+38.2%`) | `2,491.2 tok/s` | `6.6106` | `0` |
| **Phase 2 (Prefill)** | `283d59a` | `2,877.8 tok/s` (`7,349.8 ms`, `+53.9%`) | `2,750.4 tok/s` | `6.6119` | `0` |
| **Decode Memory-Roofline** | **`5737cbc`** | **`2,914.2 tok/s`** (`7,257.9 ms`, **`+55.8%`**, peak `2,917.3`) | **`2,807.9 tok/s`** | **`6.6119`** (bit-exact) | **`0` / 458** |

### B. 20K Warm-KV Decode Interleaved 3-Round Cold-Restart A/B (`bf8b431 → 5737cbc`)

| Workload (21,145-tok Warm KV) | Baseline `bf8b431` | Optimized `5737cbc` | Speedup | `rocprofv3` GPU Busy / Step |
|---|---:|---:|---:|---:|
| **Pure No-MTP (`M=1`) · 512-tok** | `58.45 tok/s` (`17.08 ms/st`) | **`63.96 tok/s` (`15.60 ms/st`)** | **`+9.43%`** | `14.659 → 13.298 ms` (`1.10×`) |
| **Pure No-MTP (`M=1`) · 1024-tok** | `58.39 tok/s` (`17.11 ms/st`) | **`64.00 tok/s` (`15.61 ms/st`)** | **`+9.61%`** | `1,561 → 1,463` dispatches/st |
| **Production MTP (`M=3`) · 512-tok** | `83.07 tok/s` (`26.63 ms/st`) | **`104.38 tok/s` (`24.73 ms/st`)** | **`+7.70%` step / `+25.65%` tok/s** | `22.886 → 20.684 ms` (`1.11×`) |
| **Production MTP (`M=3`) · 1024-tok** | `95.74 tok/s` (`26.98 ms/st`) | **`99.20 tok/s` (`24.44 ms/st`)** | **`+10.42%` step / `+3.61%` tok/s** | `1,843 → 1,727` dispatches/st |

Raw JSON snapshots and interleaved A/B data are included under [`examples/`](examples/).

---

## Repository Layout

```text
.
├── rdna35_roofline_estimator.py   # Prefill & Decode roofline models, simulators, rocprofv3 auditor, JSON comparator
├── microbench/
│   ├── Makefile                   # Build & run targets for ROCm hipcc (gfx1151)
│   ├── calibrate_gfx1151.hip      # WMMA/VALU/LDS/L2/MALL/DRAM silicon ceiling benchmarks
│   ├── calibrate_v2.hip           # VOPD dual-issue, WMMA+LDS co-issue curve, D->A hazard test
│   ├── calibrate_decode_mem.hip   # Pointer-chase latency, MLP knee, stride sweeps, MALL NT retention, SDMA, launch floor
│   ├── calibrate_decode_mem_v2.hip# Decode-occupancy compute-overlap roofline, random-row burst, 16-subchannel proof, SDMA contention
│   └── test_gtt_atomics.hip       # gfx1151 APU GTT unsafeAtomicAdd silent-drop reproducer
├── examples/
│   ├── qwen4_21k_baseline_3050cc8.json
│   ├── qwen4_21k_phase1_74196f8.json
│   ├── qwen4_21k_phase2_283d59a.json
│   ├── ab_p1_vs_p2_21k.json
│   ├── qwen4_20k_decode_nomtp_base_bf8b431.json
│   ├── qwen4_20k_decode_nomtp_opt_5737cbc.json
│   ├── qwen4_20k_decode_mtp_base_bf8b431.json
│   ├── qwen4_20k_decode_mtp_opt_5737cbc.json
│   └── ab_decode_20k_bf8b431_vs_5737cbc.json
└── LICENSE
```

## License

MIT
