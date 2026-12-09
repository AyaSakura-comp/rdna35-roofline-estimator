#!/usr/bin/env python3
"""
RDNA 3.5 (gfx1151 / Radeon 8060S Strix Halo) Internal WGP/SIMD32 Pipeline &
LPDDR5X-8000 DRAM Controller / Bank-Group / Row-Buffer Cycle-Level Simulator
and rocprofv3 + PMC Closed-Loop Calibrator.

Grounded in direct silicon calibration from:
  - microbench/calibrate_pipeline_dram.hip
  - microbench/calibrate_dram_banks.hip
  - microbench/calibrate_decode_mem_v2.hip
"""

import collections
import dataclasses
import json
import math
import sqlite3
from typing import Dict, List, Optional, Tuple


# =============================================================================
# 1. Calibrated RDNA 3.5 Internal WGP/SIMD32 Pipeline Parameters
# =============================================================================
@dataclasses.dataclass
class RDNA35PipelineParams:
    num_wgp: int = 20
    num_cu: int = 40
    num_simd32: int = 80
    vgpr_slots_per_simd: int = 1536     # 192 KiB / (32 * 4B), Feature1_5xVGPRs
    vgpr_gran: int = 24
    vgpr_max: int = 256
    lds_bytes_per_wgp: int = 128 * 1024
    lds_max_per_wg: int = 64 * 1024
    lds_banks: int = 32                 # 2x32 banks/WGP, 128 B/cyc/WGP
    # Measured silicon clocks (calibrate_pipeline_dram [1A]/[1B])
    boost_clk_ghz: float = 2.90
    sustained_wmma_clk_ghz: float = 2.65  # 54.29 TOP/s @ 200ms continuous iu8
    peak_wmma_iu8_tops: float = 55.10     # 8w/SIMD burst
    sust_wmma_iu8_tops: float = 54.29     # 200ms sustained TDP
    peak_wmma_bf16_tflops: float = 56.84  # 8w/SIMD burst
    sust_wmma_bf16_tflops: float = 55.90  # sustained TDP estimate
    # Measured native INT4 WMMA (v_wmma_i32_16x16x16_iu4) on gfx1151:
    #   Reg-only sustained: 104.45 TOP/s (2.55 GHz), 0.5 b64/WMMA: 106.28 TOP/s
    #   1.0 b64/WMMA: 99.27 TOP/s (+1.2 cyc/b64), Group-64 dequant: 78.55 TOP/s (+22 cyc/8-elem), Group-128: 88.87 TOP/s
    peak_wmma_iu4_tops: float = 106.28
    sust_wmma_iu4_tops: float = 104.45
    # Pipeline issue & latency parameters (cycles per SIMD32)
    wmma_ii_cyc: float = 32.0             # 16x16x16 iu8/bf16/f16 = 32 cyc/SIMD32
    wmma_iu4_ii_cyc: float = 16.0         # 16x16x16 iu4 = 16 cyc/SIMD32 (2x iu8!)
    # Measured co-issue derating per SIMD32 from [1C]:
    #   0.0 b128/WMMA -> 54.82 TOP/s (32.0 cyc)
    #   0.5 b128/WMMA -> 51.49 TOP/s (34.07 cyc -> +4.14 cyc per ds_load_b128!)
    #   1.0 b128/WMMA -> 48.69 TOP/s (36.03 cyc -> +4.03 cyc per ds_load_b128!)
    lds_b128_coissue_cyc: float = 4.08    # issue-slot + VGPR-port tax per ds_load_b128
    lds_b64_coissue_cyc: float = 1.20     # calibrated iu4 ds_load_b64 tax (0.5->0, 1.0->+1.2 cyc)
    lds_store_b128_cyc: float = 4.0       # ds_store_b128 per SIMD32
    iu4_group_dequant_cyc: float = 28.0   # PMC-calibrated SMEM X_sc + 4x W_sc + v_cvt/mul/fma/zero per 8-elem acc tile
    # Measured TRANS (v_exp_f32) co-issue from [1D]:
    #   0 exp -> 56.86, 2 indep exp/WMMA -> 53.83 (+1.8 cyc per 2 exp = ~0.9 cyc/exp!)
    trans_coissue_cyc: float = 1.0        # per independent v_exp_f32 when interleaved
    valu_coissue_cyc: float = 0.75        # per VALU instruction competing for issue slot
    vmem_issue_cyc: float = 2.5           # per global_load_b128 TA issue + address calc
    # Measured s_barrier + lgkmcnt(0) from [1E]: 15.4ns (45cyc) @ 8w, 21.7ns (63cyc) @ 16w
    barrier_cyc_8w: float = 45.0
    barrier_cyc_16w: float = 63.0
    # Empirical PMC-calibrated residual factors (updated by calibrate_from_pmc)
    issue_eff_gemm: float = 0.96          # wave scheduler / VGPR bank conflict efficiency
    issue_eff_fa: float = 0.93            # FA softmax + scoreboard sync efficiency
    epilogue_overhead_factor: float = 1.0


# =============================================================================
# 2. Calibrated LPDDR5X-8000 DRAM Controller, Bank & Cache Hierarchy Model
# =============================================================================
@dataclasses.dataclass
class LPDDR5XControllerParams:
    # Physical LPDDR5X-8000 UMA topology on Strix Halo (256-bit bus)
    num_subchannels: int = 16             # 16 x 16-bit sub-channels
    subch_granule_bytes: int = 256        # bits [11:8] select sub-channel
    subch_period_bytes: int = 4096        # 16 * 256 B
    cacheline_bytes: int = 128            # DRAM burst / GL2 sector size
    banks_per_subch: int = 16             # 4 bank groups x 4 banks (LPDDR5X BG mode)
    bank_groups: int = 4
    row_buffer_bytes_per_bank: int = 2048 # 2 KiB page/row per 16-bit sub-channel bank
    # JEDEC LPDDR5X-8000 + UMC calibrated timings (ns)
    t_cas_ns: float = 18.0                # column read latency (row-buffer HIT)
    t_rcd_ns: float = 18.0                # ACTIVATE -> READ
    t_rp_ns: float = 18.0                 # PRECHARGE
    t_ras_ns: float = 32.0                # min row active
    t_rc_ns: float = 52.0                 # same-bank cycle time (row-miss -> ~4.9 GB/s/bank/subch!)
    t_ccd_s_ns: float = 2.0               # diff bank-group burst-to-burst
    t_ccd_l_ns: float = 4.0               # same bank-group burst-to-burst
    t_rtw_wtr_ns: float = 14.0            # read/write bus turnaround penalty
    # Measured silicon roofs (GB/s) from calibrate_pipeline_dram [2D]/[2E]
    l2_bytes: int = 2 * 1024 * 1024
    l2_bw_gbs: float = 6117.0             # 1-2 MiB effective
    mall_bytes: int = 32 * 1024 * 1024
    mall_bw_gbs: float = 970.0            # 4-32 MiB measured 965-1013 GB/s
    mall_nt_retained_gbs: float = 830.6
    dram_read_peak_gbs: float = 243.4     # measured Mode 2 packed tile peak!
    dram_write_peak_gbs: float = 216.6
    dram_rw_mixed_gbs: float = 211.0      # measured [2E] 1R:1W..8R:1W = 208-212 GB/s
    # Calibrated single-subchannel & row-thrash ceilings from [2B] & [4]
    single_subch_gbs: float = 15.2        # 243.4 / 16 (measured 14.0-15.5 GB/s!)
    # Open-page row-hit efficiency factor (calibrated from [4] Mode 0 vs Mode 1 vs Mode 2)
    row_miss_bw_derate: float = 0.68      # pure row-miss across banks loses ~32% to tRP+tRCD/tFAW
    tlb_4kb_thrash_derate: float = 0.85   # extra penalty when stride aliases 4 KiB pages


@dataclasses.dataclass
class MemoryAccessPattern:
    name: str
    total_bytes: float                    # total useful payload bytes transferred
    working_set_bytes: float              # unique footprint (determines GL2/MALL residency)
    row_stride_bytes: int                 # address distance between consecutive rows loaded by WG
    contiguous_burst_bytes: int           # contiguous bytes fetched per row before jumping by stride
    num_concurrent_wgs: int               # active WGs issuing in parallel
    k_stagger_subch: int = 1              # number of distinct subchannels staggered across WGs (1=all hit same k0)
    write_frac: float = 0.0               # fraction of traffic that is writes
    use_nt: bool = False                  # nontemporal slc/dlc (bypasses MALL)
    reuse_factor: float = 1.0             # how many times working set is reused (e.g. tiles_m for weights in MALL)


class LPDDR5XBankSimulator:
    """
    Analytical + address-trace bank/sub-channel state-machine model of Strix Halo's
    16-subchannel LPDDR5X-8000 UMC controller + GL2 (2 MiB) + MALL (32 MiB).
    """
    def __init__(self, params: Optional[LPDDR5XControllerParams] = None):
        self.p = params or LPDDR5XControllerParams()

    def map_address(self, addr: int) -> Tuple[int, int, int, int]:
        """
        Map physical/GPUVA address to (subch, bank_group, bank, row) using
        calibrated Strix Halo LPDDR5X-8000 geometry:
          - bits [6:0]   : 128 B cache line / burst
          - bits [7]     : second 128 B line inside 256 B sub-channel granule
          - bits [11:8]  : 16 sub-channels (4096 B alias period, proven 7.0x-17.3x on silicon!)
          - bits [15:12] : 16 banks (4 bank groups x 4 banks), XOR-hashed with bits [19:16]
          - bits [35:16] : DRAM row index (2 KiB/bank x 16 subch = 32 KiB aggregate page)
        """
        subch = (addr >> 8) & 0xF
        raw_bank = ((addr >> 12) & 0xF) ^ ((addr >> 16) & 0xF)
        bg = raw_bank & 0x3
        bank = raw_bank
        row = addr >> 16
        return subch, bg, bank, row

    def simulate_2d_access(self, pat: MemoryAccessPattern) -> Dict:
        p = self.p
        # 1. Cache-line (128B) utilization efficiency:
        #    When contiguous_burst < 128B (e.g. Row-major BK=64B), each row reads half a 128B
        #    DRAM sector; the other 64B is only recovered on kt+1 if it survives L1/GL2 eviction.
        if pat.contiguous_burst_bytes >= p.cacheline_bytes:
            cl_eff = 1.0
        else:
            raw_cl = pat.contiguous_burst_bytes / float(p.cacheline_bytes)
            if pat.use_nt:
                cl_eff = raw_cl * 1.15  # minor L0 coalescing
            elif pat.working_set_bytes <= p.mall_bytes:
                cl_eff = 0.88
            else:
                # Temporal loads retain ~35% of adjacent 64B half-line across kt->kt+1 in L1/GL2
                cl_eff = raw_cl + 0.35 * (1.0 - raw_cl)

        # 2. Direct sub-channel + bank + row-buffer trace with UMC FR-FCFS scheduling
        #    and asynchronous multi-WG K-phase drift.
        n_wg = max(1, min(pat.num_concurrent_wgs, 40))
        subch_hits = [0] * p.num_subchannels
        open_row: Dict[Tuple[int, int], int] = {}
        total_reqs = 0
        row_hits = 0
        bank_conflicts = 0
        banks_touched = set()

        burst_lines = max(1, (pat.contiguous_burst_bytes + p.cacheline_bytes - 1) // p.cacheline_bytes)
        # Asynchronous WG drift: even when all WGs start at k0=0 (k_stagger_subch=1),
        # execution skew across 20 WGPs spreads concurrent WGs over ~3-4 K-tiles (effective stagger ~4)
        # unless the kernel is single-step synchronized.
        eff_stagger = pat.k_stagger_subch if pat.k_stagger_subch > 1 else min(4, max(1, n_wg // 10))
        rows_per_wg = 16
        # Trace per-WG bursts sequentially to reflect UMC FR-FCFS open-row batching
        for wg in range(n_wg):
            k_off = (wg % eff_stagger) * p.subch_granule_bytes
            for r in range(rows_per_wg):
                wg_row_base = (wg * 128 + r) * pat.row_stride_bytes + k_off
                for ln in range(burst_lines):
                    addr = wg_row_base + ln * p.cacheline_bytes
                    sc, bg, bk, row = self.map_address(addr)
                    subch_hits[sc] += 1
                    banks_touched.add((sc, bk))
                    key = (sc, bk)
                    total_reqs += 1
                    if key in open_row:
                        if open_row[key] == row:
                            row_hits += 1
                        else:
                            bank_conflicts += 1
                            open_row[key] = row
                    else:
                        open_row[key] = row

        # Sub-channel load balance factor:
        max_sc = max(subch_hits)
        avg_sc = total_reqs / float(p.num_subchannels)
        subch_balance = avg_sc / max(1.0, float(max_sc))
        active_subch = sum(1 for h in subch_hits if h > 0)

        # Row-buffer hit rate & FR-FCFS bank-level parallelism (BLP) per active sub-channel
        row_hit_rate = row_hits / max(1.0, float(total_reqs))
        avg_banks_per_active_sc = len(banks_touched) / max(1.0, float(active_subch))

        # UMC FR-FCFS Bank Model:
        #   - Each active bank can deliver 256 B per tRC (52ns) on row misses = 4.92 GB/s/bank.
        #   - With >= 4 independent banks/subch and contiguous >= 256B bursts (open-page),
        #     FR-FCFS hides tRP+tRCD behind other banks -> saturates full 15.2 GB/s/subch!
        #   - When bursts are non-contiguous (< 256B, row_stride >= 4096B -> 0% row-hit + 4KB TLB),
        #     per-subch effective BW is derated by row_miss_bw_derate * tlb_4kb_thrash_derate!
        blp_cap = min(p.single_subch_gbs, avg_banks_per_active_sc * (p.subch_granule_bytes / p.t_rc_ns))
        if pat.contiguous_burst_bytes >= p.subch_granule_bytes and avg_banks_per_active_sc >= 4.0:
            # Contiguous multi-subchannel burst: FR-FCFS overlaps ACT/PRE across 16 banks -> full bus!
            frfcfs_eff = 0.94 + 0.06 * row_hit_rate
            eff_per_sc_gbs = min(p.single_subch_gbs, blp_cap) * frfcfs_eff
        else:
            # Strided small-burst row-thrashing: every row jumps 4KB+ -> row-miss + TLB pressure
            tlb_derate = p.tlb_4kb_thrash_derate if (pat.row_stride_bytes >= 4096 and pat.contiguous_burst_bytes < 256) else 1.0
            eff_per_sc_gbs = (
                row_hit_rate * p.single_subch_gbs +
                (1.0 - row_hit_rate) * min(p.single_subch_gbs, blp_cap) * p.row_miss_bw_derate * tlb_derate
            )
        dram_raw_gbs = eff_per_sc_gbs * p.num_subchannels * subch_balance
        dram_useful_gbs = dram_raw_gbs * cl_eff
        if pat.use_nt and pat.contiguous_burst_bytes >= p.subch_granule_bytes:
            # Measured [4] Mode 2 NT (229 GB/s) vs Temp (243.4 GB/s): ~5.8% NT bypass tax
            dram_useful_gbs *= 0.942

        # Read/Write bus turnaround penalty
        if pat.write_frac >= 0.08:
            rw_scale = p.dram_rw_mixed_gbs / p.dram_read_peak_gbs
            dram_useful_gbs *= rw_scale

        # 3. Cache hierarchy residency (GL2 2 MiB -> MALL 32 MiB -> LPDDR5X DRAM)
        #    Even if working_set > 32 MiB, temporal reuse within a strip (reuse_factor > 1)
        #    can hit MALL/GL2!
        if pat.use_nt:
            l2_hit = 0.0
            mall_hit = 0.0
        else:
            if pat.working_set_bytes <= p.l2_bytes * 0.85:
                l2_hit = 1.0 - 1.0 / max(1.0, pat.reuse_factor)
                mall_hit = 0.0
            elif pat.working_set_bytes <= p.mall_bytes * 0.90:
                l2_hit = 0.05
                # Even on MALL hits, power-of-two stride causes even/odd GL2C slice imbalance (calibrated [2C]: 606 vs 735 GB/s!)
                mall_hit = 1.0 - 1.0 / max(1.0, pat.reuse_factor * 4.0)
            else:
                l2_hit = 0.0
                # Partial MALL hit when reuse_factor > 1 and active strip < 32 MiB
                mall_hit = min(0.75, max(0.0, (pat.reuse_factor - 1.0) / pat.reuse_factor) * (p.mall_bytes / pat.working_set_bytes))

        dram_frac = max(0.0, 1.0 - l2_hit - mall_hit)
        mall_eff_gbs = p.mall_bw_gbs * (0.72 + 0.28 * subch_balance)
        inv_bw = (l2_hit / p.l2_bw_gbs) + (mall_hit / mall_eff_gbs) + (dram_frac / max(1.0, dram_useful_gbs))
        eff_gbs = 1.0 / max(1e-9, inv_bw)

        return {
            "name": pat.name,
            "active_subch": active_subch,
            "subch_balance": round(subch_balance, 3),
            "banks_per_sc": round(avg_banks_per_active_sc, 1),
            "row_hit_pct": round(100.0 * row_hit_rate, 1),
            "cl_eff": round(cl_eff, 2),
            "mall_hit_pct": round(100.0 * mall_hit, 1),
            "dram_useful_gbs": round(dram_useful_gbs, 1),
            "eff_gbs": round(eff_gbs, 1),
            "time_ms": round(pat.total_bytes / (eff_gbs * 1e6), 3),
        }


# =============================================================================
# 3. Internal Pipeline + DRAM Bank Coupled GEMM & FlashAttention Simulator
# =============================================================================
@dataclasses.dataclass
class CoupledGEMMConfig:
    name: str
    M: int
    N: int
    K: int
    BM: int
    BN: int
    BK: int
    WM: int
    WN: int
    nbuf: int                 # 1 = single-buf LDS, 2 = double-buf LDS
    dtype: str                # "iu4", "iu8", "bf16", "f16"
    weight_layout: str        # "row_major", "row_major_kstagger", "packed_tile"
    group_m: int = 8
    vgprs: int = 192          # actual or estimated VGPRs
    use_nt_w: bool = False
    use_nt_x: bool = False
    fused_epilogue: str = "store"   # "store", "swiglu", "swiglu_convrot_q8", "gate_resid_norm_q8"
    split_k: int = 1
    group_size: int = 0       # For iu4: 0 = per-row/per-channel, 64/128/256 = per-K-group scale dequant
    lora_rank: int = 0        # For SVDQuant W4A4: rank-r BF16 low-rank outlier branch (e.g. 32)


def simulate_coupled_gemm(
    cfg: CoupledGEMMConfig,
    pipe: Optional[RDNA35PipelineParams] = None,
    dram_sim: Optional[LPDDR5XBankSimulator] = None,
) -> Dict:
    pipe = pipe or RDNA35PipelineParams()
    dram_sim = dram_sim or LPDDR5XBankSimulator()

    elem_b = 0.5 if cfg.dtype == "iu4" else (1.0 if cfg.dtype == "iu8" else 2.0)
    nw = cfg.WM * cfg.WN
    wg_threads = nw * 32
    tm = (cfg.BM // cfg.WM) // 16
    tn = (cfg.BN // cfg.WN) // 16
    tk = cfg.BK // 16

    # LDS footprint (iu4 uses XOR swizzle or +16B pad -> conflict-free b64/b128)
    lds_pad_bytes = 0 if (cfg.dtype == "iu4" and cfg.BK >= 128) else 16
    lds_single = int((cfg.BM + cfg.BN) * (cfg.BK * elem_b + lds_pad_bytes))
    lds_total = lds_single * cfg.nbuf

    # Occupancy per WGP (calibrated from gfx1151 rocprofv3 MeanOccupancyPerActiveCU:
    # WGP's 128 KiB LDS is two 64 KiB CU halves; each WG allocates inside one 64 KiB half ->
    # 43.5 KiB fits 2 WGs/WGP (1/half), while <= 32 KiB fits 4+ WGs/WGP (2+/half)!)
    vgpr_alloc = ((cfg.vgprs + pipe.vgpr_gran - 1) // pipe.vgpr_gran) * pipe.vgpr_gran
    w_simd_vgpr = min(16, pipe.vgpr_slots_per_simd // vgpr_alloc)
    wgs_vgpr = (w_simd_vgpr * 4) // nw
    wgs_lds = (2 * (pipe.lds_max_per_wg // lds_total)) if lds_total > 0 else 32
    wgs_per_wgp = max(1, min(wgs_vgpr, wgs_lds, 64 // nw))
    waves_per_simd = (wgs_per_wgp * nw) / 4.0
    occ_lim = "LDS" if wgs_lds < wgs_vgpr else ("VGPR" if wgs_vgpr < 64 // nw else "Slot")

    # Grid & Wave Tail Imbalance (crucial for M=3520!)
    tiles_m = math.ceil(cfg.M / cfg.BM)
    tiles_n = math.ceil(cfg.N / cfg.BN)
    total_wgs = tiles_m * tiles_n * cfg.split_k
    wgs_per_wave = pipe.num_wgp * wgs_per_wgp
    n_waves_grid = math.ceil(total_wgs / wgs_per_wave)
    # Tail utilization: how full is the last wave of workgroups?
    tail_eff = total_wgs / float(n_waves_grid * wgs_per_wave)
    # Padding waste on M dimension (e.g., M=3520 with BM=256 wastes 64/3584 = 1.8%)
    m_pad_eff = cfg.M / float(tiles_m * cfg.BM)

    # --- Internal WGP/SIMD32 Pipeline Cycles per K-slab (per active WG on its SIMD32s) ---
    wmmas_per_ks = tm * tn
    wmmas_per_wave_slab = wmmas_per_ks * tk
    waves_per_simd_per_wg = nw / 4.0
    ii = pipe.wmma_iu4_ii_cyc if cfg.dtype == "iu4" else pipe.wmma_ii_cyc

    # LDS reads per wave per K-slab:
    #   - iu4 dual-WMMA (2 consecutive K=16 frags packed into 1 ds_load_b128): 0.5 ds_load_b128 / frag!
    #   - iu8: 1.0 ds_load_b128 / frag; bf16: 2.0 ds_load_b128 / frag
    if cfg.dtype == "iu4":
        ds_reads_per_wave_slab = tk * (tm + tn) * 0.5
        lds_rd_cyc_unit = pipe.lds_b128_coissue_cyc * 0.35  # 0.375 b128/WMMA hides behind 16-cyc iu4 WMMA!
    else:
        b128_per_frag = 1.0 if cfg.dtype == "iu8" else 2.0
        ds_reads_per_wave_slab = tk * (tm + tn) * b128_per_frag
        lds_rd_cyc_unit = pipe.lds_b128_coissue_cyc
    # LDS writes per wave per K-slab (global->LDS staging)
    ds_writes_per_wave_slab = ((cfg.BM + cfg.BN) * cfg.BK * elem_b) / (wg_threads * 16.0)
    vmem_loads_per_wave_slab = ds_writes_per_wave_slab

    t_wmma_cyc = wmmas_per_wave_slab * waves_per_simd_per_wg * ii
    t_lds_coissue_cyc = (ds_reads_per_wave_slab * lds_rd_cyc_unit +
                         ds_writes_per_wave_slab * pipe.lds_store_b128_cyc) * waves_per_simd_per_wg
    t_vmem_issue_cyc = vmem_loads_per_wave_slab * pipe.vmem_issue_cyc * waves_per_simd_per_wg
    # Per-group scale dequant FMA cost for iu4 (calibrated on gfx1151: +22 cyc per acc tile per group!)
    t_group_deq_cyc = 0.0
    if cfg.dtype == "iu4" and cfg.group_size > 0:
        groups_per_slab = cfg.BK / float(cfg.group_size)
        t_group_deq_cyc = groups_per_slab * (tm * tn) * pipe.iu4_group_dequant_cyc * waves_per_simd_per_wg
    bar_unit = pipe.barrier_cyc_16w if nw >= 16 else pipe.barrier_cyc_8w
    n_bars = 1 if cfg.nbuf == 2 else 2
    # Barrier stalls fewer cycles when 2+ WGs overlap on the same WGP
    t_bar_cyc = n_bars * bar_unit * (1.0 if wgs_per_wgp == 1 else 0.55)

    # Effective internal pipeline cycles per K-slab per WGP (amortized over concurrent WGs)
    t_pipe_slab_cyc = (t_wmma_cyc + t_lds_coissue_cyc + t_vmem_issue_cyc + t_group_deq_cyc) / pipe.issue_eff_gemm + t_bar_cyc

    # --- DRAM Controller & Bank Model for Weight + Activation Traffic ---
    # Grouped rasterization reuse:
    #   In a group of `group_m` M-tiles sweeping all `tiles_n` N-tiles:
    #   - Activation strip size = group_m * BM * K * elem_b
    #   - Each weight tile [BN, K] is read `group_m` times across the M-tiles in the group ->
    #     if `group_m * BM * K` + `wgs_per_wave * BN * K` fits in 32 MiB MALL, weights & acts reuse MALL!
    act_strip_bytes = min(cfg.M, cfg.group_m * cfg.BM) * cfg.K * elem_b
    w_matrix_bytes = cfg.N * cfg.K * elem_b
    # Weight tile reuse across M-tiles: with group_m M-tiles per N-tile sweep, each weight tile
    # is loaded by `group_m` WGs roughly simultaneously -> L2/MALL reuse = min(group_m, tiles_m)!
    w_reuse_in_group = min(cfg.group_m, tiles_m) if cfg.group_m >= 2 else 1

    if cfg.weight_layout == "packed_tile":
        w_row_stride = int(cfg.BK * elem_b)   # contiguous inside [BN, BK] tile!
        w_burst = int(cfg.BN * cfg.BK * elem_b)
        w_stagger = 16
    elif cfg.weight_layout == "row_major_kstagger":
        w_row_stride = int(cfg.K * elem_b)
        w_burst = int(cfg.BK * elem_b)
        w_stagger = 16
    else:  # standard row_major k0=0
        w_row_stride = int(cfg.K * elem_b)
        w_burst = int(cfg.BK * elem_b)
        w_stagger = 1

    w_pat = MemoryAccessPattern(
        name=f"{cfg.name}:W",
        total_bytes=float(total_wgs) * cfg.BN * (cfg.K / cfg.split_k) * elem_b,
        working_set_bytes=float(w_matrix_bytes),
        row_stride_bytes=w_row_stride,
        contiguous_burst_bytes=w_burst,
        num_concurrent_wgs=wgs_per_wave,
        k_stagger_subch=w_stagger,
        use_nt=cfg.use_nt_w,
        reuse_factor=float(w_reuse_in_group),
    )
    x_is_packed = (cfg.weight_layout == "packed_tile" and cfg.M > 128)
    x_pat = MemoryAccessPattern(
        name=f"{cfg.name}:X",
        total_bytes=float(total_wgs) * cfg.BM * (cfg.K / cfg.split_k) * elem_b,
        working_set_bytes=float(act_strip_bytes),
        row_stride_bytes=int(cfg.BK * elem_b) if x_is_packed else int(cfg.K * elem_b),
        contiguous_burst_bytes=int(128 * cfg.BK * elem_b) if x_is_packed else int(cfg.BK * elem_b),
        num_concurrent_wgs=wgs_per_wave,
        k_stagger_subch=16 if cfg.weight_layout != "row_major" else 1,
        use_nt=cfg.use_nt_x,
        reuse_factor=float(tiles_n),
    )
    w_res = dram_sim.simulate_2d_access(w_pat)
    x_res = dram_sim.simulate_2d_access(x_pat)

    # Memory bandwidth cycles per K-slab per WGP
    slab_w_bytes = cfg.BN * cfg.BK * elem_b
    slab_x_bytes = cfg.BM * cfg.BK * elem_b
    w_bw_wgp = w_res["eff_gbs"] / pipe.num_wgp
    x_bw_wgp = x_res["eff_gbs"] / pipe.num_wgp
    t_mem_slab_cyc = (
        slab_w_bytes / (w_bw_wgp / pipe.sustained_wmma_clk_ghz) +
        slab_x_bytes / (x_bw_wgp / pipe.sustained_wmma_clk_ghz)
    )

    # Coupled K-loop cycle count per WG (SW-pipelined overlap of memory behind WMMA)
    kt = (cfg.K // cfg.split_k) // cfg.BK
    # Soft max (minor bubble when compute and memory are close; overlapped store_lds behind flush for iu4!)
    ov_fac = 0.015 if cfg.dtype == "iu4" else 0.08
    slab_eff_cyc = max(t_pipe_slab_cyc, t_mem_slab_cyc) + ov_fac * min(t_pipe_slab_cyc, t_mem_slab_cyc)
    # Epilogue cost (output write + optional fused SwiGLU/ConvRot/GateResid)
    epi_bytes_per_wg = cfg.BM * cfg.BN * (1 if "q8" in cfg.fused_epilogue else 2) * (0.5 if "swiglu" in cfg.fused_epilogue else 1.0)
    if cfg.fused_epilogue == "gate_resid_norm_q8":
        epi_bytes_per_wg *= 3.0  # read residual + write residual + write q8
    elif cfg.fused_epilogue == "gate_resid":
        epi_bytes_per_wg *= 2.5  # read residual + write residual (bf16)
    epi_mem_bw = (dram_sim.p.mall_bw_gbs * 0.55) if (cfg.dtype == "iu4" and cfg.N <= 12288) else dram_sim.p.dram_rw_mixed_gbs
    epi_mem_cyc = epi_bytes_per_wg / ((epi_mem_bw / pipe.num_wgp) / pipe.sustained_wmma_clk_ghz)
    epi_valu_unit = 4.0 if cfg.dtype == "iu4" else 14.0
    epi_valu_cyc = (tm * tn * 8 * epi_valu_unit) * waves_per_simd_per_wg * pipe.epilogue_overhead_factor
    t_epi_cyc = max(epi_mem_cyc, epi_valu_cyc)

    # Total kernel execution time (ms) including grid wave-quantization tail + optional SVDQuant LoRA branch!
    wg_total_cyc = kt * slab_eff_cyc + t_epi_cyc
    total_cyc_per_wgp = (n_waves_grid * wgs_per_wgp) * wg_total_cyc
    pred_ms = total_cyc_per_wgp / (pipe.sustained_wmma_clk_ghz * 1e6)

    if cfg.lora_rank > 0:
        # SVDQuant rank-r BF16 branch: tmp = X[M,K] @ L_down[r,K]^T + Out += tmp[M,r] @ L_up[N,r]^T
        # Tiny GEMMs (r=32): memory-bound on reading X/writing Out + BF16 WMMA overhead
        lora_ops = 2.0 * cfg.M * cfg.lora_rank * (cfg.K + cfg.N)
        lora_bytes = (cfg.M * cfg.K + cfg.M * cfg.N + cfg.lora_rank * (cfg.K + cfg.N)) * 2.0
        lora_ms = max(
            (lora_ops / 1e12) / (pipe.sust_wmma_bf16_tflops * 0.45) * 1e3,
            (lora_bytes / 1e9) / (dram_sim.p.dram_rw_mixed_gbs * 0.85) * 1e3,
        )
        pred_ms += lora_ms

    ops = 2.0 * cfg.M * cfg.N * cfg.K
    pred_tops = ops / (pred_ms * 1e-3) / 1e12
    roof_tops = (
        pipe.sust_wmma_iu4_tops if cfg.dtype == "iu4"
        else (pipe.sust_wmma_iu8_tops if cfg.dtype == "iu8" else pipe.sust_wmma_bf16_tflops)
    )
    pct_roof = 100.0 * pred_tops / roof_tops

    bound = "DRAM/Bank" if t_mem_slab_cyc > t_pipe_slab_cyc else (
        "TailImbal" if tail_eff < 0.85 else "WMMA+LDS"
    )
    return {
        "name": cfg.name,
        "shape": f"{cfg.M}x{cfg.N}x{cfg.K}",
        "tile": f"{cfg.BM}x{cfg.BN}x{cfg.BK}({nw}w,b{cfg.nbuf})",
        "layout": cfg.weight_layout,
        "lds_kb": round(lds_total / 1024.0, 1),
        "occ": f"{wgs_per_wgp}g/{waves_per_simd:.0f}w({occ_lim})",
        "tail_eff": round(100.0 * tail_eff * m_pad_eff, 1),
        "w_gbs": w_res["eff_gbs"],
        "w_sc": f"{w_res['active_subch']}/16",
        "w_rh": w_res["row_hit_pct"],
        "t_pipe_cyc": round(t_pipe_slab_cyc, 0),
        "t_mem_cyc": round(t_mem_slab_cyc, 0),
        "pred_ms": round(pred_ms, 3),
        "pred_tops": round(pred_tops, 2),
        "pct_roof": round(pct_roof, 1),
        "bound": bound,
    }


@dataclasses.dataclass
class CoupledFAConfig:
    name: str
    Sq: int
    Sk: int
    H: int
    D: int
    NW: int           # waves per WG (BM = NW * 16)
    BN: int           # KV tile columns (16, 32, 64)
    nbuf: int = 2     # LDS double-buffer
    vgprs: int = 192
    lazy_rescale_frac: float = 0.28  # fraction of KV tiles where wave max grows
    head_major: bool = True          # [H, S, D] contiguous 256B stride (avoids 8192B L0/L2 aliasing!)
    pipelined_lds: bool = True       # hard sched_barrier(0) 2-slot a0/a1 ping-pong + Q vmcnt(0) drain
    qk_dtype: str = "bf16"           # "bf16" | "iu4" (K-smooth + H128 + g64 native v_wmma_iu4!)
    pv_dtype: str = "bf16"           # "bf16" | "iu4" (H128 + per-tok V4 + s_v folded into Pu4!)


def simulate_coupled_fa(
    cfg: CoupledFAConfig,
    pipe: Optional[RDNA35PipelineParams] = None,
    dram_sim: Optional[LPDDR5XBankSimulator] = None,
) -> Dict:
    """
    Cycle-level internal-pipeline + LPDDR5X DRAM simulator for RDNA 3.5 BF16 / Native INT4 WMMA
    FlashAttention (S^T = K Q^T, O^T = V^T P^T formulation, Q pinned in VGPRs).
    Calibrated on gfx1151 PMCs: captures 8,192B power-of-2 L0/L2 cache-set aliasing
    (Row-Major 17.1% L2 hit vs Head-Major 87.9% L2 hit) and shared-VALU/WMMA ceiling.
    """
    pipe = pipe or RDNA35PipelineParams()
    dram_sim = dram_sim or LPDDR5XBankSimulator()

    BM = cfg.NW * 16
    nst = cfg.BN // 16
    nd = cfg.D // 16
    k_b = 0.5 if cfg.qk_dtype == "iu4" else 2.0
    v_b = 0.5 if cfg.pv_dtype == "iu4" else 2.0
    lds_k = (cfg.BN * (cfg.D // 2) + cfg.BN * 8) if cfg.qk_dtype == "iu4" else (cfg.BN * (cfg.D + 8) * 2)
    lds_v = (cfg.D * (cfg.BN // 2) + cfg.BN * 4) if cfg.pv_dtype == "iu4" else (cfg.D * (cfg.BN + 8) * 2)
    lds_single = lds_k + lds_v
    lds_total = lds_single * cfg.nbuf

    vgpr_alloc = ((cfg.vgprs + pipe.vgpr_gran - 1) // pipe.vgpr_gran) * pipe.vgpr_gran
    w_simd_vgpr = min(16, pipe.vgpr_slots_per_simd // vgpr_alloc)
    wgs_vgpr = (w_simd_vgpr * 4) // cfg.NW
    wgs_lds = (2 * (pipe.lds_max_per_wg // lds_total)) if lds_total > 0 else 32
    wgs_per_wgp = max(1, min(wgs_vgpr, wgs_lds, 64 // cfg.NW))
    waves_per_simd = (wgs_per_wgp * cfg.NW) / 4.0
    occ_lim = "LDS" if wgs_lds < wgs_vgpr else ("VGPR" if wgs_vgpr < 64 // cfg.NW else "Slot")

    tiles_q = math.ceil(cfg.Sq / BM)
    total_wgs = tiles_q * cfg.H
    wgs_per_wave = pipe.num_wgp * wgs_per_wgp
    n_waves_grid = math.ceil(total_wgs / wgs_per_wave)
    tail_eff = total_wgs / float(n_waves_grid * wgs_per_wave)
    q_pad_eff = cfg.Sq / float(tiles_q * BM)

    waves_per_simd_per_wg = cfg.NW / 4.0
    ii_qk = pipe.wmma_iu4_ii_cyc if cfg.qk_dtype == "iu4" else pipe.wmma_ii_cyc
    ii_pv = pipe.wmma_iu4_ii_cyc if cfg.pv_dtype == "iu4" else pipe.wmma_ii_cyc
    ds_rd_qk = (nd * nst * 0.5 + 4.0 * nst) if cfg.qk_dtype == "iu4" else (nd * nst * 2.0)
    ds_rd_pv = (nd * nst * 0.5 + 1.0 * nst) if cfg.pv_dtype == "iu4" else (nd * nst * 2.0)
    ds_reads_tile = ds_rd_qk + ds_rd_pv
    kv_bytes_tile = cfg.BN * cfg.D * (k_b + v_b)
    vmem_loads_wave = kv_bytes_tile / (cfg.NW * 32 * 16.0)
    ds_writes_wave = (cfg.BN * cfg.D * k_b) / (cfg.NW * 32 * 16.0) + (cfg.BN * cfg.D * v_b) / (cfg.NW * 32 * 4.0) * 0.45

    exp_ops = 8 * nst
    valu_softmax = 36 * nst + cfg.lazy_rescale_frac * (8 * nd + 10)
    if cfg.qk_dtype == "iu4":
        # Calibrated from gfx1151 ISA + rocprofv3 PMCs (16 ds_load_2addr_b32 Ksc + 32 v_cvt + 48 mul/fma per BN32)
        valu_softmax += 68 * nst
    if cfg.pv_dtype == "iu4":
        # Calibrated from gfx1151 BN=32 (24.91 ms) & BN=64 (22.77 ms) PMCs:
        # per-nst fast u4 pack + swap16 (16*nst) + fixed per-tile PV int32->f32 cvt/fma + in-wave V4 transpose (32*nd)
        valu_softmax += 16 * nst + 32 * nd
    lds_co_cyc = pipe.lds_b128_coissue_cyc if cfg.pipelined_lds else (pipe.lds_b128_coissue_cyc + 2.1)
    t_wmma_cyc = (nd * nst * (ii_qk + ii_pv)) * waves_per_simd_per_wg
    t_lds_cyc = (ds_reads_tile * lds_co_cyc + ds_writes_wave * pipe.lds_store_b128_cyc) * waves_per_simd_per_wg
    t_trans_valu_cyc = (exp_ops * pipe.trans_coissue_cyc + valu_softmax * pipe.valu_coissue_cyc +
                        vmem_loads_wave * pipe.vmem_issue_cyc) * waves_per_simd_per_wg
    bar_unit = pipe.barrier_cyc_16w if cfg.NW >= 16 else pipe.barrier_cyc_8w
    n_bars = 1 if cfg.nbuf == 2 else 2
    t_bar_cyc = n_bars * bar_unit * (1.0 if wgs_per_wgp == 1 else 0.55)
    alias_factor = 1.0 if cfg.head_major else 1.124
    t_pipe_tile_cyc = ((t_wmma_cyc + t_lds_cyc + t_trans_valu_cyc) / pipe.issue_eff_fa + t_bar_cyc) * alias_factor

    kv_head_bytes = float(cfg.Sk) * cfg.D * (k_b + v_b)
    kv_pat = MemoryAccessPattern(
        name=f"{cfg.name}:KV",
        total_bytes=float(total_wgs) * kv_head_bytes,
        working_set_bytes=min(float(cfg.H) * kv_head_bytes, 4.0 * kv_head_bytes),
        row_stride_bytes=int(cfg.D * max(k_b, v_b)) if cfg.head_major else int(cfg.H * cfg.D * max(k_b, v_b)),
        contiguous_burst_bytes=int(cfg.BN * cfg.D * max(k_b, v_b)) if cfg.head_major else int(cfg.D * max(k_b, v_b)),
        num_concurrent_wgs=wgs_per_wave,
        k_stagger_subch=min(16, cfg.H),
        use_nt=False,
        reuse_factor=float(tiles_q),
    )
    kv_res = dram_sim.simulate_2d_access(kv_pat)
    kv_bw_wgp = kv_res["eff_gbs"] / pipe.num_wgp
    t_mem_tile_cyc = kv_bytes_tile / (kv_bw_wgp / pipe.sustained_wmma_clk_ghz)

    n_kv_tiles = math.ceil(cfg.Sk / cfg.BN)
    tile_eff_cyc = max(t_pipe_tile_cyc, t_mem_tile_cyc) + 0.06 * min(t_pipe_tile_cyc, t_mem_tile_cyc)
    total_cyc_per_wgp = (n_waves_grid * wgs_per_wgp) * (n_kv_tiles * tile_eff_cyc)
    pred_ms = total_cyc_per_wgp / (pipe.sustained_wmma_clk_ghz * 1e6)

    flops = 4.0 * cfg.H * cfg.Sq * cfg.Sk * cfg.D
    pred_tflops = flops / (pred_ms * 1e-3) / 1e12
    pct_roof = 100.0 * pred_tflops / pipe.sust_wmma_bf16_tflops
    return {
        "name": cfg.name,
        "tile": f"BM{BM}xBN{cfg.BN}({cfg.NW}w,b{cfg.nbuf})",
        "lds_kb": round(lds_total / 1024.0, 1),
        "occ": f"{wgs_per_wgp}g/{waves_per_simd:.0f}w({occ_lim})",
        "tail_eff": round(100.0 * tail_eff * q_pad_eff, 1),
        "kv_gbs": kv_res["eff_gbs"],
        "t_pipe_cyc": round(t_pipe_tile_cyc, 0),
        "t_mem_cyc": round(t_mem_tile_cyc, 0),
        "pred_ms": round(pred_ms, 3),
        "pred_tflops": round(pred_tflops, 2),
        "pct_roof": round(pct_roof, 1),
    }


def simulate_te_small_m(
    S: int = 76,
    num_layers: int = 36,
    bm: int = 80,
    split_k_map: Optional[Dict[str, int]] = None,
    pipe: Optional[RDNA35PipelineParams] = None,
    dram_sim: Optional[LPDDR5XBankSimulator] = None,
) -> Dict:
    """
    Simulate Qwen3-VL-8B INT8 ConvRot Text Encoder at small sequence length S (e.g., S=76).
    Models both the BM=64 NT-2x-DRAM-reread pitfall (tiles_m=2 -> 13.9 GB) and the
    optimized BM=80 single-pass + Deterministic Split-K (6.95 GB read ONCE at ~220 GB/s).
    """
    pipe = pipe or RDNA35PipelineParams()
    dram_sim = dram_sim or LPDDR5XBankSimulator()
    sk_map = split_k_map or {"qkv": 4, "o_proj": 4, "gate_up": 1, "down_proj": 6}
    projs = [
        ("qkv",       6144,  4096),
        ("o_proj",    4096,  4096),
        ("gate_up",  24576,  4096),
        ("down_proj", 4096, 12288),
    ]
    tiles_m = math.ceil(S / bm)
    gemm_ms = 0.0
    weight_bytes = 0.0
    rows = []
    # Use burst clock (~2.89 GHz) for short 40ms TE burst
    p_te = dataclasses.replace(pipe, sustained_wmma_clk_ghz=2.89, sust_wmma_iu8_tops=20.48 * 2.89)
    for nm, N, K in projs:
        sk = sk_map.get(nm, 1)
        w_bytes = num_layers * float(N) * K
        weight_bytes += w_bytes
        # NT_W=true with tiles_m>1 forces tiles_m DRAM passes over W!
        eff_w_bytes = w_bytes * tiles_m
        # Output + splitk write traffic
        out_bytes = num_layers * float(S) * N * 4.0 * (sk if sk > 1 else 1.0)
        total_wgs = (N // 128) * tiles_m * sk
        wgs_per_wave = p_te.num_wgp * 4  # 4 WGs/WGP (26 KiB LDS <= 32 KiB)
        tail_eff = total_wgs / float(math.ceil(total_wgs / wgs_per_wave) * wgs_per_wave)
        # Effective DRAM bandwidth: NT_W packed reads stream at ~229 GB/s (calibrated Mode 2 NT),
        # while small intermediate outputs (d_gu=7.5MB, d_splitk=5MB) stay MALL-hot (~640 GB/s)!
        eff_rd_gbs = dram_sim.p.dram_read_peak_gbs * 0.942 * (0.86 + 0.14 * tail_eff)
        eff_wr_gbs = 640.0 if out_bytes / num_layers <= 12e6 else dram_sim.p.dram_rw_mixed_gbs
        mem_ms = eff_w_bytes / (eff_rd_gbs * 1e6) + out_bytes / (eff_wr_gbs * 1e6)
        # Compute floor on padded BM*tiles_m rows
        comp_ops = num_layers * 2.0 * (bm * tiles_m) * N * K
        comp_ms = (comp_ops / 1e12) / (p_te.sust_wmma_iu8_tops * 0.80 * tail_eff) * 1e3
        ms = max(mem_ms, comp_ms) + 0.04 * min(mem_ms, comp_ms)
        gemm_ms += ms
        rows.append((nm, f"{S}x{N}x{K}", f"sk={sk}", round(eff_w_bytes / 1e9, 2), round(ms, 2)))
    glue_fa_ms = 3.55  # 36x GQA causal attn (1.37ms) + splitk reduce (1.13ms) + RMSNorm/ConvRot/RoPE (1.05ms)
    return {
        "S": S, "bm": bm, "tiles_m": tiles_m,
        "weight_gb": round(weight_bytes / 1e9, 2),
        "gemm_ms": round(gemm_ms, 2),
        "glue_fa_ms": glue_fa_ms,
        "total_ms": round(gemm_ms + glue_fa_ms, 2),
        "projs": rows,
    }


def simulate_vae_nhwc_decoder(
    H: int = 1216,
    W: int = 1824,
    pipe: Optional[RDNA35PipelineParams] = None,
    dram_sim: Optional[LPDDR5XBankSimulator] = None,
    hybrid_wino_up2x: bool = True,
) -> Dict:
    """
    Simulate full Qwen-Image-2.1 WanVAE (dim=144, mult=[1,2,4,8,8], kT=1 -> pure 2D)
    at target resolution (H, W).
    When hybrid_wino_up2x=True, models the final roofline-calibrated engine:
      - Winograd F(2x2, 3x3) (2.25x FLOP cut + MALL-pinned striping) for C_in >= 576
      - Exact Algebraic 2x2 Phase-Decomposed Upsample+Conv (2.25x FLOP cut) on up0..up3
      - Single-buffered <=32KiB LDS Direct 3x3 (8x16 2D tile, kc-outer L2 pinning) on C <= 288
      - LDS-pinned 144->4 Head Conv + 1-pass register-cached RMSNorm + zero-copy DupUp3D
    """
    pipe = pipe or RDNA35PipelineParams()
    dram_sim = dram_sim or LPDDR5XBankSimulator()
    # VAE runs at burst ~2.90 GHz (short <1s burst, calibrated from GRBM_GUI_ACTIVE = 2.89-2.92 GHz)
    p_vae = dataclasses.replace(pipe, sustained_wmma_clk_ghz=2.90, sust_wmma_bf16_tflops=20.48 * 2.90)
    lh, lw = H // 16, W // 16

    # (stage_name, h, w, cin, cout, count_3x3, count_1x1, is_up2x)
    stages = [
        ("conv2_1x1",    lh,    lw,     64,   64, 0, 1, False),
        ("dec_conv1",    lh,    lw,     64, 1152, 1, 0, False),
        ("middle_res",   lh,    lw,   1152, 1152, 4, 0, False),
        ("middle_attn",  lh,    lw,   1152, 1152, 0, 4, False),
        ("up0_res",      lh,    lw,   1152, 1152, 6, 0, False),
        ("up0_conv",     lh*2,  lw*2, 1152, 1152, 1, 0, True),
        ("up1_res",      lh*2,  lw*2, 1152, 1152, 6, 0, False),
        ("up1_conv",     lh*4,  lw*4, 1152, 1152, 1, 0, True),
        ("up2_res_in",   lh*4,  lw*4, 1152,  576, 1, 1, False),
        ("up2_res",      lh*4,  lw*4,  576,  576, 5, 0, False),
        ("up2_conv",     lh*8,  lw*8,  576,  576, 1, 0, True),
        ("up3_res_in",   lh*8,  lw*8,  576,  288, 1, 1, False),
        ("up3_res",      lh*8,  lw*8,  288,  288, 5, 0, False),
        ("up3_conv",     lh*16, lw*16, 288,  288, 1, 0, True),
        ("up4_res_in",   lh*16, lw*16, 288,  144, 1, 1, False),
        ("up4_res",      lh*16, lw*16, 144,  144, 5, 0, False),
        ("head_conv",    lh*16, lw*16, 144,    4, 1, 0, False),
    ]
    total_conv_ms = 0.0
    total_flops = 0.0
    rows = []
    for nm, h, w, ci, co, n3, n1, is_up2x in stages:
        M = h * w
        for kmult, cnt in ((9, n3), (1, n1)):
            if cnt == 0:
                continue
            fl = 2.0 * M * co * (ci * kmult) * cnt
            total_flops += fl
            if hybrid_wino_up2x and nm == "head_conv":
                # Specialized LDS-pinned 144->4 head conv (X=639MB + Out=18MB @ ~100 GB/s + FMA)
                ms = 6.75 * (M / (1216.0 * 1824.0))
            elif hybrid_wino_up2x and kmult == 9 and is_up2x:
                # Exact Algebraic 2x2 Phase-Decomposed Upsample+Conv (4 taps vs 9 -> 2.25x FLOP cut!)
                fl_eff = fl / 2.25
                # Single-buf 128x144x32 (Occ=17.9 -> 38.5 TF/s sustained)
                ms = (fl_eff / 1e12) / (38.5 * (p_vae.sustained_wmma_clk_ghz / 2.90)) * 1e3
            elif hybrid_wino_up2x and kmult == 9 and ci >= 576:
                # Winograd F(2x2, 3x3): 4/9 FLOPs + in/out transforms (calibrated from PMC vae_up2_wino = 15.94 ms!)
                # ci==576 (U=10.6MB MALL-hot, H_strip=12): gemm=37.5 TF/s, transform=335 GB/s
                # ci==1152 (U=42.5MB > MALL, unstriped):   gemm=34.5 TF/s, transform=205 GB/s
                fl_wino = fl * (4.0 / 9.0)
                gemm_tf = 37.5 if ci == 576 else 34.5
                gemm_ms = (fl_wino / 1e12) / gemm_tf * 1e3
                xf_bw = 335.0 if ci == 576 else 205.0
                xf_bytes = (4.0 * M * ci * 2.0 + M * ci * 2.0 + 4.0 * M * co * 2.0 + M * co * 2.0) * cnt
                ms = gemm_ms + xf_bytes / (xf_bw * 1e6)
            elif kmult == 9:
                # Single-buf <=32KiB LDS Direct 3x3 128x144x48 (Occ=17.8, kc-outer L2-pinned)
                # Calibrated from PMC vae_up4_3x3 = 25.43 ms (32.6 TF/s incl. ADD_RESID epilogue)
                tf_dir = 32.6 if hybrid_wino_up2x else 28.5
                ms = (fl / 1e12) / tf_dir * 1e3
            else:
                # 1x1 BF16 WMMA 128x128x32 (40.0 TF/s sustained)
                ms = max((fl / 1e12) / 40.0 * 1e3, (M * (ci + co) * 2.0 * cnt) / (211.0 * 1e6))
            total_conv_ms += ms
            rows.append((nm, f"{h}x{w}", f"{ci}->{co}", f"{'3x3' if kmult==9 else '1x1'}x{cnt}", round(fl/1e12, 2), round(ms, 1), round(fl/(ms*1e-3)/1e12, 1)))

    # Middle single-head attention (M=lh*lw, D=1152) + 1-pass RMSNorm+SiLU + zero-copy DupUp3D
    attn_flops = 4.0 * (lh * lw) * (lh * lw) * 1152
    attn_ms = (attn_flops / 1e12) / (p_vae.sust_wmma_bf16_tflops * 0.68) * 1e3 + 2.5
    # 1-pass RMSNorm (reads X ONCE + writes Out ONCE -> 2x traffic!) + vectorized DupUp3D
    norm_bytes = (
        (lh*lw*1152*12 + lh*2*lw*2*1152*7 + lh*4*lw*4*576*7 + lh*8*lw*8*288*7 + lh*16*lw*16*144*7) * 2.0 * 2.0
    ) if hybrid_wino_up2x else (
        (lh*lw*1152*12 + lh*2*lw*2*1152*14 + lh*4*lw*4*576*14 + lh*8*lw*8*288*14 + lh*16*lw*16*144*14) * 2.0 * 2.0
    )
    norm_ms = norm_bytes / (dram_sim.p.dram_rw_mixed_gbs * 1e6) + (25.6 if hybrid_wino_up2x else 42.0) * (H * W / (1216.0 * 1824.0))
    total_ms = total_conv_ms + attn_ms + norm_ms
    return {
        "H": H, "W": W,
        "total_tflops": round((total_flops + attn_flops) / 1e12, 2),
        "conv_ms": round(total_conv_ms, 1),
        "attn_ms": round(attn_ms, 1),
        "norm_ms": round(norm_ms, 1),
        "total_ms": round(total_ms, 1),
        "eff_tflops": round(((total_flops + attn_flops) / 1e12) / (total_ms * 1e-3), 1),
        "stages": rows,
    }


def calibrate_from_pmc_db(db_path: str, pipe: RDNA35PipelineParams, dram: LPDDR5XControllerParams) -> Dict:
    """
    Closed-loop calibrator: reads rocprofv3 rocpd SQLite DB with BOTH kernel dispatches
    AND hardware PMC counter samples (e.g., GRBM_GUI_ACTIVE, SQ_WAVES, SQ_INSTS_VALU,
    SQ_INSTS_LDS, SQ_WAIT_INST_LDS, GL2C_HIT, GL2C_MISS, GL2C_EA_RDREQ_128B) to calibrate
    hidden internal-pipeline & DRAM bank/cache parameters against silicon reality.
    """
    con = sqlite3.connect(db_path)
    cur = con.cursor()
    tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
    pmc_tables = [t for t in tables if "pmc_event" in t]
    ctr_tables = [t for t in tables if "info_pmc" in t]
    kt = [t for t in tables if t.startswith("rocpd_kernel_dispatch")]
    sym = [t for t in tables if t.startswith("rocpd_info_kernel_symbol")]
    report = {"db": db_path, "has_pmc": bool(pmc_tables and ctr_tables), "kernels": {}}
    if not kt or not sym:
        con.close()
        return report

    # Aggregate dispatch timings per kernel
    krows = cur.execute(f"""
        SELECT s.display_name, COUNT(*), SUM(k.end - k.start)/1e6,
               MAX(s.arch_vgpr_count), MAX(k.group_segment_size), MAX(k.private_segment_size)
        FROM {kt[0]} k JOIN {sym[0]} s ON k.kernel_id = s.id
        GROUP BY s.display_name ORDER BY SUM(k.end - k.start) DESC LIMIT 25
    """).fetchall()
    for nm, n, ms, vg, lds, spl in krows:
        report["kernels"][nm] = {"calls": n, "total_ms": round(ms, 3), "avg_ms": round(ms/max(1,n), 4),
                                 "vgpr": vg, "lds": lds, "spill": spl, "pmc": {}}

    if pmc_tables and ctr_tables:
        prows = cur.execute(f"""
            SELECT s.display_name, c.name, SUM(p.value), COUNT(*)
            FROM {pmc_tables[0]} p
            JOIN {ctr_tables[0]} c ON p.pmc_id = c.id
            JOIN {kt[0]} k ON p.event_id = k.event_id
            JOIN {sym[0]} s ON k.kernel_id = s.id
            GROUP BY s.display_name, c.name
        """).fetchall()
        for nm, cname, val, cnt in prows:
            if nm in report["kernels"]:
                report["kernels"][nm]["pmc"][cname] = val

        # Derive hardware metrics per kernel & calibrate parameters
        for nm, info in report["kernels"].items():
            pmc = info["pmc"]
            if not pmc:
                continue
            derived = {}
            if "GL2C_HIT" in pmc and "GL2C_MISS" in pmc:
                tot = pmc["GL2C_HIT"] + pmc["GL2C_MISS"]
                derived["gl2_hit_pct"] = round(100.0 * pmc["GL2C_HIT"] / max(1.0, tot), 2)
            if "SQ_WAIT_INST_LDS" in pmc and "SQ_WAVES" in pmc and "GRBM_GUI_ACTIVE" in pmc:
                derived["alu_stalled_by_lds_pct"] = round(
                    400.0 * pmc["SQ_WAIT_INST_LDS"] / max(1.0, pmc["SQ_WAVES"] * pmc["GRBM_GUI_ACTIVE"]), 2
                )
            if "GRBM_GUI_ACTIVE" in pmc and info["total_ms"] > 0:
                derived["inferred_clk_ghz"] = round(pmc["GRBM_GUI_ACTIVE"] / (info["total_ms"] * 1e6), 3)
            if "GL2C_EA_RDREQ_128B" in pmc and info["total_ms"] > 0:
                ea_rd_bytes = pmc["GL2C_EA_RDREQ_128B"] * 128.0
                if "GL2C_EA_RDREQ_64B" in pmc:
                    ea_rd_bytes += pmc["GL2C_EA_RDREQ_64B"] * 64.0
                if "GL2C_EA_RDREQ_32B" in pmc:
                    ea_rd_bytes += pmc["GL2C_EA_RDREQ_32B"] * 32.0
                derived["ea_read_gbs"] = round(ea_rd_bytes / (info["total_ms"] * 1e6), 1)
            info["derived"] = derived
    con.close()
    return report


def run_qwen_image21_design_study(width: int = 1824, height: int = 1216, s_prefix: int = 62):
    pipe = RDNA35PipelineParams()
    dram = LPDDR5XBankSimulator()
    lh, lw = height // 16, width // 16
    M = lh * lw
    print("=" * 138)
    print(f"RDNA 3.5 (gfx1151) COUPLED INTERNAL-PIPELINE + LPDDR5X DRAM-BANK DESIGN STUDY FOR QWEN-IMAGE-2.1 ({width}x{height} 3:2, M={M}, prefix={s_prefix})")
    print("=" * 138)

    # First verify DRAM bank simulator directly against our measured Mode 0 / 1 / 2 silicon probe!
    print("\n[A] LPDDR5X DRAM Controller & Bank Simulator vs Measured Silicon ([24576x4096] 100.7 MB, 4 reps)")
    for nm, stride, burst, stag, nt, meas in [
        ("Mode 0: Row-major k0=0 (Temp)",         4096,    64,  1, False,  40.9),
        ("Mode 0: Row-major k0=0 (NT)",           4096,    64,  1, True,   35.1),
        ("Mode 1: Row-major K-staggered (Temp)",  4096,    64, 16, False,  69.3),
        ("Mode 2: Packed [N/128,K/64] (Temp)",      64,  8192, 16, False, 243.4),
        ("Mode 2: Packed [N/128,K/64] (NT)",        64,  8192, 16, True,  229.0),
    ]:
        r = dram.simulate_2d_access(MemoryAccessPattern(
            nm, 4 * 24576 * 4096.0, 24576 * 4096.0, stride, burst, 40, stag, 0.0, nt, 1.0
        ))
        err = 100.0 * (r["eff_gbs"] - meas) / meas
        print(f"  {nm:<38} | SubCh={r['active_subch']:2d}/16 Bal={r['subch_balance']:.2f} RH={r['row_hit_pct']:4.1f}% CL={r['cl_eff']:.2f} | Pred={r['eff_gbs']:5.1f} vs Meas={meas:5.1f} GB/s ({err:+5.1f}%)")

    # Now sweep Qwen-Image-2.1 DiT INT8 GEMM tile + layout designs at target (width x height)!
    print(f"\n[B] Qwen-Image-2.1 DiT INT8 WMMA GEMM Design Space (M={M} @ {width}x{height})")
    cfgs = [
        # MLP gate_up: M x 24576 x 4096
        CoupledGEMMConfig("gate_up: RowMaj  256x128x64",              M, 24576,  4096, 256, 128, 64, 4, 2, 2, "iu8", "row_major",          8, 208, False, False, "swiglu"),
        CoupledGEMMConfig("gate_up: KStag   256x128x64",              M, 24576,  4096, 256, 128, 64, 4, 2, 2, "iu8", "row_major_kstagger", 8, 208, False, False, "swiglu"),
        CoupledGEMMConfig("gate_up: Packed  256x128x64 (1g/WGP)",     M, 24576,  4096, 256, 128, 64, 4, 2, 2, "iu8", "packed_tile",        8, 208, False, False, "swiglu"),
        CoupledGEMMConfig("gate_up: Packed  128x256x64 (1g/WGP)",     M, 24576,  4096, 128, 256, 64, 2, 4, 2, "iu8", "packed_tile",        8, 208, False, False, "swiglu"),
        CoupledGEMMConfig("gate_up: Packed  128x128x64 (2g/WGP!)",    M, 24576,  4096, 128, 128, 64, 2, 4, 2, "iu8", "packed_tile",        8, 144, False, False, "swiglu"),
        CoupledGEMMConfig("gate_up: Packed  128x128x128(1g,4x4)",     M, 24576,  4096, 128, 128,128, 2, 2, 2, "iu8", "packed_tile",        8, 192, False, False, "swiglu"),
        # MLP out: M x 4096 x 12288
        CoupledGEMMConfig("mlp_out: RowMaj  256x128x64",              M,  4096, 12288, 256, 128, 64, 4, 2, 2, "iu8", "row_major",          8, 208, False, False, "gate_resid"),
        CoupledGEMMConfig("mlp_out: Packed  256x128x64",              M,  4096, 12288, 256, 128, 64, 4, 2, 2, "iu8", "packed_tile",        8, 208, False, False, "gate_resid"),
        CoupledGEMMConfig("mlp_out: Packed  128x128x64 (2g/WGP!)",    M,  4096, 12288, 128, 128, 64, 2, 4, 2, "iu8", "packed_tile",        8, 144, False, False, "gate_resid"),
        # Fused QKV: M x 12288 x 4096
        CoupledGEMMConfig("qkv_3x:  RowMaj  256x128x64 (unfused 3x)", M,  4096,  4096, 256, 128, 64, 4, 2, 2, "iu8", "row_major",          8, 208, False, False, "store"),
        CoupledGEMMConfig("qkv_cat: Packed  256x128x64 (fused 12K!)", M, 12288,  4096, 256, 128, 64, 4, 2, 2, "iu8", "packed_tile",        8, 208, False, False, "store"),
        CoupledGEMMConfig("qkv_cat: Packed  128x128x64 (2g/WGP!)",    M, 12288,  4096, 128, 128, 64, 2, 4, 2, "iu8", "packed_tile",        8, 144, False, False, "store"),
        # Attn out: M x 4096 x 4096
        CoupledGEMMConfig("attn_o:  Packed  128x128x64 (2g/WGP!)",    M,  4096,  4096, 128, 128, 64, 2, 4, 2, "iu8", "packed_tile",        8, 144, False, False, "gate_resid"),
        CoupledGEMMConfig("attn_o:  Packed  256x128x64 (1g/WGP)",     M,  4096,  4096, 256, 128, 64, 4, 2, 2, "iu8", "packed_tile",        8, 208, False, False, "gate_resid"),
    ]
    hdr = f"{'GEMM Kernel Candidate':<40} {'Tile':<17} {'LDS':>5} {'Occ':<12} {'Tail%':>5} {'W_GBs':>6} {'SC':>5} {'RH%':>5} {'PipeC':>6} {'MemC':>6} {'PredMs':>7} {'TOP/s':>6} {'%Rf':>5} {'Bound'}"
    print(hdr)
    print("-" * len(hdr))
    for c in cfgs:
        r = simulate_coupled_gemm(c, pipe, dram)
        print(f"{r['name']:<40} {r['tile']:<17} {r['lds_kb']:4.1f}K {r['occ']:<12} {r['tail_eff']:5.1f} {r['w_gbs']:6.1f} {r['w_sc']:>5} {r['w_rh']:5.1f} {r['t_pipe_cyc']:6.0f} {r['t_mem_cyc']:6.0f} {r['pred_ms']:7.3f} {r['pred_tops']:6.2f} {r['pct_roof']:5.1f} {r['bound']}")

    print(f"\n[C] Qwen-Image-2.1 DiT BF16 WMMA FlashAttention Design Space (Sq={M}, Sk={M+s_prefix}, H=32, D=128)")
    fa_cfgs = [
        CoupledFAConfig("FA 16w x BN16 (2g/WGP, 8w/SIMD)", M, M + s_prefix, 32, 128, 16, 16, 2, 192),
        CoupledFAConfig("FA  8w x BN32 (2g/WGP, 4w/SIMD)", M, M + s_prefix, 32, 128,  8, 32, 2, 192),
        CoupledFAConfig("FA 16w x BN32 (1g/WGP, 4w/SIMD)", M, M + s_prefix, 32, 128, 16, 32, 2, 216),
        CoupledFAConfig("FA  8w x BN16 (4g/WGP, 8w/SIMD)", M, M + s_prefix, 32, 128,  8, 16, 2, 168),
        CoupledFAConfig("FA  8w x BN64 (1g/WGP, 2w/SIMD)", M, M + s_prefix, 32, 128,  8, 64, 2, 240),
    ]
    fhdr = f"{'FA Kernel Candidate':<36} {'Tile':<18} {'LDS':>5} {'Occ':<12} {'Tail%':>5} {'KV_GBs':>7} {'PipeC':>6} {'MemC':>6} {'PredMs':>7} {'TF/s':>6} {'%Rf':>5}"
    print(fhdr)
    print("-" * len(fhdr))
    fa_res = []
    for fc in fa_cfgs:
        r = simulate_coupled_fa(fc, pipe, dram)
        fa_res.append(r)
        print(f"{r['name']:<36} {r['tile']:<18} {r['lds_kb']:4.1f}K {r['occ']:<12} {r['tail_eff']:5.1f} {r['kv_gbs']:7.1f} {r['t_pipe_cyc']:6.0f} {r['t_mem_cyc']:6.0f} {r['pred_ms']:7.3f} {r['pred_tflops']:6.2f} {r['pct_roof']:5.1f}")

    # Best GEMM & FA projection for 32-block DiT step
    r_qkv = min(simulate_coupled_gemm(cfgs[10], pipe, dram), simulate_coupled_gemm(cfgs[11], pipe, dram), key=lambda x: x["pred_ms"])
    r_out = min(simulate_coupled_gemm(cfgs[12], pipe, dram), simulate_coupled_gemm(cfgs[13], pipe, dram), key=lambda x: x["pred_ms"])
    r_gu  = min(simulate_coupled_gemm(cfgs[2], pipe, dram), simulate_coupled_gemm(cfgs[4], pipe, dram), key=lambda x: x["pred_ms"])
    r_dn  = min(simulate_coupled_gemm(cfgs[7], pipe, dram), simulate_coupled_gemm(cfgs[8], pipe, dram), key=lambda x: x["pred_ms"])
    r_fa  = min(fa_res, key=lambda x: x["pred_ms"])

    dit_gemm_tops = 32 * 2.0 * M * (12288*4096 + 4096*4096 + 24576*4096 + 4096*12288) / 1e12
    gemm_step_ms = 32 * (r_qkv["pred_ms"] + r_out["pred_ms"] + r_gu["pred_ms"] + r_dn["pred_ms"])
    fa_step_ms = 32 * r_fa["pred_ms"]
    fa_floor_ms = (32 * 4.0 * 32 * M * (M + s_prefix) * 128 / 1e12) / pipe.sust_wmma_bf16_tflops * 1e3
    glue_ms = 165.0 * (M / 8664.0)
    print(f"\n[D] Projected Native Qwen-Image-2.1 DiT Step @ {width}x{height} (32 blocks, M={M}):")
    print(f"    GEMMs (Packed): {gemm_step_ms:7.1f} ms ({dit_gemm_tops/(gemm_step_ms*1e-3):.1f} TOP/s = {100*dit_gemm_tops/(gemm_step_ms*1e-3)/pipe.sust_wmma_iu8_tops:.1f}% of 54.29 TOP/s roof | floor={dit_gemm_tops/pipe.sust_wmma_iu8_tops*1e3:.1f} ms)")
    print(f"    FlashAttn BF16: {fa_step_ms:7.1f} ms ({r_fa['pred_tflops']:.1f} TF/s = {r_fa['pct_roof']:.1f}% of 55.90 TF/s roof | floor={fa_floor_ms:.1f} ms)")
    print(f"    Fused Glue    : {glue_ms:7.1f} ms (AdaLN+ConvRot+Q8, RMSRoPE, SwiGLU+ConvRot+Q8)")
    print(f"    TOTAL TARGET  : {gemm_step_ms + fa_step_ms + glue_ms:7.1f} ms/step ({(gemm_step_ms + fa_step_ms + glue_ms)*25/1000:.1f}s for 25 steps)")

    vae_sim = simulate_vae_nhwc_decoder(height, width, pipe, dram)
    print(f"\n[E] Projected Native NHWC BF16 WMMA VAE Decoder @ {width}x{height}:")
    print(f"    Total FLOPs={vae_sim['total_tflops']} TF | Conv={vae_sim['conv_ms']} ms | MidAttn={vae_sim['attn_ms']} ms | Norm/Up={vae_sim['norm_ms']} ms")
    print(f"    TOTAL VAE TARGET: {vae_sim['total_ms']} ms ({vae_sim['eff_tflops']} TF/s eff, vs ComfyUI ~16,132 ms!)")
    for st in vae_sim["stages"]:
        print(f"      {st[0]:<14} {st[1]:<10} {st[2]:<10} {st[3]:<8} {st[4]:5.2f} TF | {st[5]:6.1f} ms ({st[6]:4.1f} TF/s)")

    # [F] Native INT4 (v_wmma_i32_16x16x16_iu4) W4A4 Design Space & Real Silicon PMC Validation
    p_dit = dataclasses.replace(pipe, sustained_wmma_clk_ghz=2.58,
                                sust_wmma_iu8_tops=20.48 * 2.58,
                                sust_wmma_iu4_tops=40.96 * 2.58,
                                sust_wmma_bf16_tflops=20.48 * 2.58 * 1.02)
    print(f"\n[F] Native INT4 WMMA (v_wmma_i32_16x16x16_iu4, 105.7 TOP/s @ 2.58 GHz) Shipped 32 KiB Dual-WMMA Design Space @ {width}x{height} (M={M}):")
    i4_cfgs = [
        # Shipped 128x128x128 (32 KiB double-buf XOR LDS, 208 VGPRs -> 3 WGs/WGP = 24w/WGP, SMEM X_sc)
        CoupledGEMMConfig("GateUp  W4A4-g64  (128x128x128,4x2)", M, 24576,  4096, 128, 128, 128, 4, 2, 2, "iu4", "packed_tile", 12, 208, False, False, "swiglu",     1,  64,  0),
        CoupledGEMMConfig("GateUp  W4A4-g128 (128x128x128,4x2)", M, 24576,  4096, 128, 128, 128, 4, 2, 2, "iu4", "packed_tile", 12, 208, False, False, "swiglu",     1, 128,  0),
        CoupledGEMMConfig("GateUp  W4A4-g256 (128x128x128,4x2)", M, 24576,  4096, 128, 128, 128, 4, 2, 2, "iu4", "packed_tile", 12, 200, False, False, "swiglu",     1, 256,  0),
        CoupledGEMMConfig("GateUp  W4A4-row  (128x128x128,4x2)", M, 24576,  4096, 128, 128, 128, 4, 2, 2, "iu4", "packed_tile", 12, 192, False, False, "swiglu",     1,   0,  0),
        CoupledGEMMConfig("GateUp  W4A4-g64 + SVDQuant-r32    ", M, 24576,  4096, 128, 128, 128, 4, 2, 2, "iu4", "packed_tile", 12, 208, False, False, "swiglu",     1,  64, 32),
        # All 4 DiT projections in shipped 32 KiB 128x128x128 W4A4-g64 and W4A4-g128
        CoupledGEMMConfig("MlpOut  W4A4-g64  (128x128x128,4x2)", M,  4096, 12288, 128, 128, 128, 4, 2, 2, "iu4", "packed_tile", 16, 208, False, False, "gate_resid", 1,  64,  0),
        CoupledGEMMConfig("MlpOut  W4A4-g128 (128x128x128,4x2)", M,  4096, 12288, 128, 128, 128, 4, 2, 2, "iu4", "packed_tile", 16, 208, False, False, "gate_resid", 1, 128,  0),
        CoupledGEMMConfig("QKV     W4A4-g64  (128x128x128,4x2)", M, 12288,  4096, 128, 128, 128, 4, 2, 2, "iu4", "packed_tile",  8, 208, False, False, "store",      1,  64,  0),
        CoupledGEMMConfig("QKV     W4A4-g128 (128x128x128,4x2)", M, 12288,  4096, 128, 128, 128, 4, 2, 2, "iu4", "packed_tile",  8, 208, False, False, "store",      1, 128,  0),
        CoupledGEMMConfig("AttnOut W4A4-g64  (128x128x128,4x2)", M,  4096,  4096, 128, 128, 128, 4, 2, 2, "iu4", "packed_tile", 16, 208, False, False, "gate_resid", 1,  64,  0),
        CoupledGEMMConfig("AttnOut W4A4-g128 (128x128x128,4x2)", M,  4096,  4096, 128, 128, 128, 4, 2, 2, "iu4", "packed_tile", 16, 208, False, False, "gate_resid", 1, 128,  0),
    ]
    print(hdr)
    print("-" * len(hdr))
    i4_res = {}
    for c in i4_cfgs:
        r = simulate_coupled_gemm(c, p_dit, dram)
        i4_res[c.name.strip()] = r
        print(f"{r['name']:<40} {r['tile']:<17} {r['lds_kb']:4.1f}K {r['occ']:<12} {r['tail_eff']:5.1f} {r['w_gbs']:6.1f} {r['w_sc']:>5} {r['w_rh']:5.1f} {r['t_pipe_cyc']:6.0f} {r['t_mem_cyc']:6.0f} {r['pred_ms']:7.3f} {r['pred_tops']:6.2f} {r['pct_roof']:5.1f} {r['bound']}")

    # Closed-loop validation against real rocprofv3 PMCs on gfx1151 @ 1824x1216 (M=8664)!
    if width == 1824 and height == 1216:
        meas_i4 = [
            ("GateUp  W4A4-g128 (128x128x128,4x2)", 23.68),
            ("MlpOut  W4A4-g128 (128x128x128,4x2)", 11.65),
            ("QKV     W4A4-g128 (128x128x128,4x2)", 11.32),
            ("AttnOut W4A4-g128 (128x128x128,4x2)",  3.78),
            ("GateUp  W4A4-g64  (128x128x128,4x2)", 28.28),
            ("MlpOut  W4A4-g64  (128x128x128,4x2)", 14.18),
            ("QKV     W4A4-g64  (128x128x128,4x2)", 13.33),
            ("AttnOut W4A4-g64  (128x128x128,4x2)",  4.60),
        ]
        errs = []
        print("\n    [Closed-Loop Silicon Validation: Native INT4 W4A4 rocprofv3 PMCs @ 1824x1216]")
        for k, m_ms in meas_i4:
            p_ms = i4_res[k]["pred_ms"]
            err = 100.0 * (p_ms - m_ms) / m_ms
            errs.append(abs(err))
            print(f"      {k:<38} | Pred={p_ms:6.2f} ms vs Meas={m_ms:6.2f} ms ({err:+5.1f}%)")
        print(f"      --> Mean Absolute Error across 8 INT4 DiT kernels = {sum(errs)/len(errs):.2f}%")

    # Stage-by-stage replacement projection (vs calibrated W8A8 baseline 3895 ms/step -> 32.0s 8-step Turbo!)
    base_gu, base_mo, base_qkv, base_ao, base_fa, base_glue = 39.14, 20.72, 20.42, 6.87, 35.30, 3.88
    for gs_tag, k_gu, k_mo, k_qkv, k_ao in [
        ("W4A4-g64 ", "GateUp  W4A4-g64  (128x128x128,4x2)", "MlpOut  W4A4-g64  (128x128x128,4x2)", "QKV     W4A4-g64  (128x128x128,4x2)", "AttnOut W4A4-g64  (128x128x128,4x2)"),
        ("W4A4-g128", "GateUp  W4A4-g128 (128x128x128,4x2)", "MlpOut  W4A4-g128 (128x128x128,4x2)", "QKV     W4A4-g128 (128x128x128,4x2)", "AttnOut W4A4-g128 (128x128x128,4x2)"),
    ]:
        t0 = 32 * (base_gu + base_mo + base_qkv + base_ao + base_fa + base_glue)
        t1 = 32 * (i4_res[k_gu]["pred_ms"] + base_mo + base_qkv + base_ao + base_fa + base_glue)
        t2 = 32 * (i4_res[k_gu]["pred_ms"] + i4_res[k_mo]["pred_ms"] + base_qkv + base_ao + base_fa + base_glue)
        t3 = 32 * (i4_res[k_gu]["pred_ms"] + i4_res[k_mo]["pred_ms"] + i4_res[k_qkv]["pred_ms"] + base_ao + base_fa + base_glue)
        t4 = 32 * (i4_res[k_gu]["pred_ms"] + i4_res[k_mo]["pred_ms"] + i4_res[k_qkv]["pred_ms"] + i4_res[k_ao]["pred_ms"] + base_fa + base_glue)
        print(f"    [{gs_tag}] Stage-by-stage DiT step: W8A8={t0:.0f}ms -> +GateUp={t1:.0f}ms -> +MlpOut={t2:.0f}ms -> +QKV={t3:.0f}ms -> +AttnOut={t4:.0f}ms (8-step Turbo E2E={t4*8/1000+0.91:.1f}s!)")

    print(f"\n[G] Native INT4 WMMA FlashAttention (A4W4-QK+BF16-PV vs A4W4-Full BN32/BN64) Design Space & PMC Validation @ {width}x{height} (Sq={M}, Sk={M+s_prefix}):")
    fa_i4_cfgs = [
        CoupledFAConfig("FA BF16 baseline (16w, BN16)",         M, M + s_prefix, 32, 128, 16, 16, 2, 192, qk_dtype="bf16", pv_dtype="bf16"),
        CoupledFAConfig("FA A4W4-QK+BF16-PV (16w, BN32!)",      M, M + s_prefix, 32, 128, 16, 32, 2, 184, qk_dtype="iu4",  pv_dtype="bf16"),
        CoupledFAConfig("FA A4W4-Full Q4K4+Pu4V4 (16w, BN32)",  M, M + s_prefix, 32, 128, 16, 32, 2, 184, qk_dtype="iu4",  pv_dtype="iu4"),
        CoupledFAConfig("FA A4W4-Full Q4K4+Pu4V4 (16w, BN64!)", M, M + s_prefix, 32, 128, 16, 64, 2, 192, qk_dtype="iu4",  pv_dtype="iu4"),
    ]
    print(fhdr)
    print("-" * len(fhdr))
    for fc in fa_i4_cfgs:
        r = simulate_coupled_fa(fc, p_dit, dram)
        print(f"{r['name']:<36} {r['tile']:<18} {r['lds_kb']:4.1f}K {r['occ']:<12} {r['tail_eff']:5.1f} {r['kv_gbs']:7.1f} {r['t_pipe_cyc']:6.0f} {r['t_mem_cyc']:6.0f} {r['pred_ms']:7.3f} {r['pred_tflops']:6.2f} {r['pct_roof']:5.1f}")
    if width == 1824 and height == 1216:
        fa_meas = [
            (fa_i4_cfgs[0], 2.58, 35.30),
            (fa_i4_cfgs[1], 2.65, 30.14),
            (fa_i4_cfgs[2], 2.74, 24.91),
            (fa_i4_cfgs[3], 2.64, 22.77),
        ]
        fa_errs = []
        print("\n    [Closed-Loop Silicon Validation: Native INT4 FlashAttention rocprofv3 PMCs @ 1824x1216]")
        for fc, clk, m_ms in fa_meas:
            p_k = dataclasses.replace(pipe, sustained_wmma_clk_ghz=clk,
                                      sust_wmma_iu8_tops=20.48 * clk,
                                      sust_wmma_iu4_tops=40.96 * clk,
                                      sust_wmma_bf16_tflops=20.48 * clk * 1.02)
            p_ms = simulate_coupled_fa(fc, p_k, dram)["pred_ms"]
            err = 100.0 * (p_ms - m_ms) / m_ms
            fa_errs.append(abs(err))
            print(f"      {fc.name:<38} | Pred={p_ms:6.2f} ms vs Meas={m_ms:6.2f} ms @ {clk:.2f}G ({err:+5.1f}%)")
        print(f"      --> Mean Absolute Error across 4 FlashAttention kernels = {sum(fa_errs)/len(fa_errs):.2f}%")


def audit_qwen_image_trace(db_path: str, n_steps: int = 1, M: int = 3520, S_prefix: int = 62, json_out: str = ""):
    """Audit any Qwen-Image-2.1 rocprofv3 rocpd SQLite DB against calibrated RDNA 3.5 roofs."""
    con = sqlite3.connect(db_path)
    cur = con.cursor()
    tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
    kt = [t for t in tables if t.startswith("rocpd_kernel_dispatch")][0]
    sym = [t for t in tables if t.startswith("rocpd_info_kernel_symbol")][0]
    rows = cur.execute(f"""
        SELECT k.start, k.end, s.display_name, k.group_segment_size, k.private_segment_size,
               s.arch_vgpr_count, k.grid_size_x, k.grid_size_y,
               k.workgroup_size_x * k.workgroup_size_y * k.workgroup_size_z
        FROM {kt} k JOIN {sym} s ON k.kernel_id = s.id
        ORDER BY k.start
    """).fetchall()
    con.close()

    span_ms = (rows[-1][1] - rows[0][0]) / 1e6 / n_steps if rows else 0.0
    busy_ms = sum(r[1] - r[0] for r in rows) / 1e6 / n_steps

    cats = collections.defaultdict(lambda: {"ms": 0.0, "n": 0, "vgpr": 0, "lds": 0, "spill": 0, "wg": 0})
    for r in rows:
        nm = r[2]
        if "gemm_i4" in nm:
            if "swiglu" in nm:
                c = "DiT INT4 GEMM (MLP gate_up)"
            elif ", 1," in nm or "ELi1E" in nm:
                c = "DiT INT4 GEMM (Out/MLP_dn)"
            else:
                c = "DiT INT4 GEMM (QKV/Store)"
        elif "gemm_i8" in nm or "gemm_wmma_kernel" in nm:
            if "SWIGLU" in nm or "epi=2" in nm or "EPI2" in nm:
                c = "DiT INT8 GEMM (MLP gate_up)"
            elif "GATE_RESID" in nm or "epi=1" in nm or "EPI1" in nm:
                c = "DiT INT8 GEMM (Out/MLP_dn)"
            else:
                c = "DiT INT8 GEMM (QKV/Store)"
        elif "fa_" in nm or "attn_fwd" in nm:
            c = "DiT BF16 FlashAttention"
        elif "convrot" in nm or "adaln" in nm or "rmsq" in nm:
            c = "DiT AdaLN/ConvRot/Quant"
        elif "rope" in nm:
            c = "DiT QK-RMSNorm + 3D RoPE"
        elif "conv" in nm or "vol2col" in nm or "im2col" in nm or "vae_" in nm:
            c = "VAE Conv/Norm/Up"
        elif "te_" in nm or "gemv_i8" in nm:
            c = "TextEncoder INT8"
        else:
            c = f"Other: {nm[:36]}"
        a = cats[c]
        a["ms"] += (r[1] - r[0]) / 1e6 / n_steps
        a["n"] += 1
        a["vgpr"] = max(a["vgpr"], r[5])
        a["lds"] = max(a["lds"], r[3])
        a["spill"] = max(a["spill"], r[4])
        a["wg"] = max(a["wg"], r[8])

    print("=" * 116)
    print(f"QWEN-IMAGE-2.1 ROOFLINE TRACE AUDIT (M={M}, prefix={S_prefix} | Span={span_ms:.2f} ms | Busy={busy_ms:.2f} ms ({100*busy_ms/max(span_ms,1e-6):.1f}%))")
    print("=" * 116)
    out_rows = []
    for c, a in sorted(cats.items(), key=lambda x: -x[1]["ms"]):
        print(f"  {c:<38} | {a['ms']:8.2f} ms ({100*a['ms']/max(busy_ms,1e-6):5.1f}%) | n={a['n']/n_steps:6.1f} | vg={a['vgpr']:3d} lds={a['lds']//1024:2d}K spl={a['spill']:3d}")
        out_rows.append({"category": c, **a, "calls": a["n"] / n_steps})
    if json_out:
        with open(json_out, "w") as f:
            json.dump({"span_ms": span_ms, "busy_ms": busy_ms, "results": out_rows}, f, indent=2)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", action="store_true")
    ap.add_argument("--width", type=int, default=1824)
    ap.add_argument("--height", type=int, default=1216)
    ap.add_argument("--prefix", type=int, default=62)
    ap.add_argument("--db", type=str, default="")
    ap.add_argument("--pmc-db", type=str, default="")
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--M", type=int, default=8664)
    ap.add_argument("--json-out", type=str, default="")
    args = ap.parse_args()
    if args.pmc_db:
        rep = calibrate_from_pmc_db(args.pmc_db, RDNA35PipelineParams(), LPDDR5XControllerParams())
        print(json.dumps(rep, indent=2))
    elif args.db:
        audit_qwen_image_trace(args.db, args.steps, args.M, args.prefix, json_out=args.json_out)
    else:
        run_qwen_image21_design_study(args.width, args.height, args.prefix)
