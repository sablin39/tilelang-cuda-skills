# Profiling CUDA / CuTe C++: `%globaltimer` Perfetto Traces, NCU, and Nsys

Select the lightest profiling tool that answers the active bottleneck question, and always record final latency numbers from **uninstrumented** binaries.

| Question | Tool |
| --- | --- |
| Which warp role (TMA load vs MMA vs epilogue) stalls, or which SM/CTA/peer-CTA creates a tail bubble? | **`%globaltimer` + `%smid` (+ optional `%cluster_ctarank`) in-kernel trace** -> Perfetto `.json` (Section 1) |
| Which hardware unit, memory level, bank conflict, or SASS stall counter limits the kernel? | **Nsight Compute (`ncu`)** with `-lineinfo` (Section 2) |
| Are multi-stream compute + communication (`NCCL` / `Reshard`) or same-stream PDL kernels overlapping? | **Nsight Systems (`nsys`) + NVTX 3** (Section 3) |

---

## 1. Zero-dependency in-kernel warp timeline tracing (`%globaltimer` -> Perfetto)

NVIDIA does not ship a public C++ IKET header in CUTLASS. In native CUDA and CuTe C++, sample the hardware-synchronized 64-bit nanosecond [`%globaltimer`](ptx-docs/10-special-registers/10.28-special-registers-globaltimer-globaltimer_lo-globaltimer_hi.md) (`sm_30`+) and [`%smid`](ptx-docs/10-special-registers/10.8-special-registers-smid.md) registers from one elected lane per warp, gated behind `#ifdef ENABLE_KERNEL_TRACE` so production builds incur zero overhead.

When diagnosing 2-CTA (`.cta_group::2`) peer stalls on `sm_100a`/`sm_100f` or `sm_103a`/`sm_103f` (or general cluster skew on `sm_90`+), optionally record [`%cluster_ctarank`](ptx-docs/10-special-registers/10.16-special-registers-cluster_ctarank.md) (`sm_90`+, `0 <= %cluster_ctarank < %cluster_nctarank`) in the existing alignment padding of `KernelTraceSpan` (zero extra memory traffic). Because a 2-CTA pair differs only in bit 0 of `%cluster_ctarank`, comparing even (`(ctarank & 1) == 0`) and odd (`(ctarank & 1) == 1`) peer CTAs immediately exposes asymmetric TMA arrival, `tcgen05.mma` leader stalls, or `tcgen05.dealloc.cta_group::2` waits. Add [`%clusterid.x`](ptx-docs/10-special-registers/10.12-special-registers-clusterid.md) into the remaining padding if multiple clusters share a single SM wave.

> **PTX notes:** `%globaltimer` is a tools-oriented, target-specific nanosecond clock; `%smid` returns the current SM (`0` to `%nsmid - 1`, not guaranteed contiguous) at read time.

### Device header (`kernel_trace.cuh`)

```cpp
#pragma once
#include <stdint.h>

struct __align__(16) KernelTraceSpan {
    uint64_t start_ns;
    uint32_t dur_ns;
    uint32_t block_id;  // linearized 3D CTA index (supports grids > 65,535 and 2D/3D grids)
    uint16_t smid;
    uint16_t warp_id;   // linearized warp index within CTA
    uint16_t tag;
    uint16_t ctarank;   // optional %cluster_ctarank (0 when not in a cluster / < sm_90)
};
static_assert(sizeof(KernelTraceSpan) == 32, "KernelTraceSpan must match Python SPAN_FMT");

#ifdef ENABLE_KERNEL_TRACE
__device__ __forceinline__ uint64_t read_globaltimer_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
    return t;
}

__device__ __forceinline__ uint16_t read_smid() {
    uint32_t s;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
    return static_cast<uint16_t>(s);
}

__device__ __forceinline__ uint16_t read_cluster_ctarank() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t r;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
    return static_cast<uint16_t>(r);
#else
    return 0;
#endif
}

__device__ __forceinline__ uint32_t trace_linear_tid() {
    return threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
}

__device__ __forceinline__ uint32_t trace_linear_bid() {
    return blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
}

__device__ __forceinline__ bool trace_leader_lane() {
    return (trace_linear_tid() & 31u) == 0u;  // safe for 1D/2D/3D blockDim (or cute::elect_one_sync())
}

struct WarpPhaseTimer {
    KernelTraceSpan* buf;
    uint32_t* counter;
    uint32_t capacity;
    uint64_t t0;
    uint16_t tag;
    bool active;

    __device__ __forceinline__ WarpPhaseTimer(
        KernelTraceSpan* buf_, uint32_t* counter_, uint32_t cap_, uint16_t tag_, bool enable = true)
        : buf(buf_), counter(counter_), capacity(cap_), tag(tag_), active(enable && buf_ && trace_leader_lane()) {
        if (active) t0 = read_globaltimer_ns();
    }

    __device__ __forceinline__ ~WarpPhaseTimer() {
        if (!active) return;
        uint64_t t1 = read_globaltimer_ns();
        uint32_t slot = atomicAdd(counter, 1u);
        if (slot < capacity) {
            buf[slot] = KernelTraceSpan{
                t0,
                static_cast<uint32_t>(t1 - t0),
                trace_linear_bid(),
                read_smid(),
                static_cast<uint16_t>(trace_linear_tid() >> 5),
                tag,
                read_cluster_ctarank(),
            };
        }
    }
};
#define KERNEL_TRACE_CONCAT_INNER(a, b) a##b
#define KERNEL_TRACE_CONCAT(a, b) KERNEL_TRACE_CONCAT_INNER(a, b)
#define KERNEL_TRACE_SPAN(buf, cnt, cap, tag_id) \
    WarpPhaseTimer KERNEL_TRACE_CONCAT(_trace_guard_, __LINE__)((buf), (cnt), (cap), (tag_id))
#else
#define KERNEL_TRACE_SPAN(buf, cnt, cap, tag_id) ((void)0)
#endif
```

> **Tip**: When timing asynchronous instructions (`cp.async.bulk.tensor`, `wgmma.mma_async`, `tcgen05.{mma,ld,st}`), close the `KERNEL_TRACE_SPAN` scope **after** the corresponding completion wait (`mbarrier.try_wait`, `warpgroup_wait`, `tcgen05.wait`), otherwise you measure only issue latency. If high-frequency inner loops make `atomicAdd(counter, 1u)` perturb timing, partition `buf` statically per `(trace_linear_bid() * warps_per_block + warp_id) * MAX_EVENTS_PER_WARP` and keep a register `local_idx++` per warp for zero atomic traffic.

### Host exporter to Chrome Trace / Perfetto JSON

Allocate `spans = torch.empty((cap, 32), dtype=torch.uint8, device="cuda")` (matching `sizeof(KernelTraceSpan) == 32`) and `count = torch.zeros(1, dtype=torch.int32, device="cuda")`, run **one** warmed launch, synchronize, and export:

```python
import json, struct
from pathlib import Path

SPAN_FMT = "<QIIHHHH8x"  # matches __align__(16) KernelTraceSpan (24 bytes padded to 32 bytes)

def export_perfetto_trace(raw_bytes: bytes, count: int, tag_names: dict[int, str],
                          role_names: dict[int, str], out_path: str) -> None:
    stride = struct.calcsize(SPAN_FMT)
    spans = [struct.unpack_from(SPAN_FMT, raw_bytes, i * stride) for i in range(min(count, len(raw_bytes) // stride))]
    if not spans:
        raise ValueError("No trace spans recorded; check ENABLE_KERNEL_TRACE and capacity")
    t_min = min(s[0] for s in spans)
    events = [
        {
            "name": tag_names.get(tag, f"tag_{tag}"),
            "ph": "X",
            "ts": (start_ns - t_min) / 1e3,   # microseconds for Chrome/Perfetto JSON
            "dur": dur_ns / 1e3,
            "pid": f"SM {smid:03d}",
            "tid": f"CTA {block_id:05d} (rank {ctarank}) Warp {warp_id:02d} ({role_names.get(warp_id, 'worker')})",
            "args": {"block": block_id, "cluster_ctarank": ctarank},
        }
        for start_ns, dur_ns, block_id, smid, warp_id, tag, ctarank in spans
    ]
    Path(out_path).write_text(json.dumps({"traceEvents": events}))
```

Open `out_path` in `ui.perfetto.dev` (or analyze programmatically in Python) to measure:
1. **Producer-consumer bubbles**: gap between TMA `mbarrier` wait start and completion on MMA warps, or TMEM/epilogue wait gaps.
2. **Pipeline overlap**: whether TMA load spans overlap `wgmma`/`tcgen05` compute spans on the same SM (and across even/odd `%cluster_ctarank` peers for `.cta_group::2`).
3. **Wave quantization & load-balance tail**: makespan spread across SMs in the final wave, including whether CLC tile stealing drains work evenly.

---

## 2. Nsight Compute (`ncu`) hardware counters & stall diagnosis

Compile with `-lineinfo` and profile **one** warmed launch of the target kernel:

```bash
# Discover available sets/sections on the installed NCU version first if needed:
ncu --list-sets
ncu --list-sections

# Bounded single-launch capture (regex avoids signature/template mismatch):
ncu --kernel-name 'regex:.*my_kernel.*' --launch-skip 10 --launch-count 1 \
    --set basic --section SpeedOfLight --section MemoryWorkloadAnalysis \
    --section WarpStateStats --section Occupancy --section LaunchStats \
    -o runs/kernel_report python bench_target.py

# Export or inspect details from the saved .ncu-rep without re-running GPU work:
ncu --import runs/kernel_report.ncu-rep --page details --csv > runs/ncu_details.csv
```

### High-signal NCU metrics to inspect

| Bottleneck domain | Key NCU metrics / indicators | Typical fix |
| --- | --- | --- |
| **Top-level ceiling** | `gpu__time_duration.sum`, `sm__throughput.avg.pct_of_peak_sustained_elapsed`, `dram__throughput.avg.pct_of_peak_sustained_elapsed`, `lts__t_sectors.avg.pct_of_peak_sustained_elapsed` | Classify compute-bound vs DRAM-bound vs L2-bound vs latency-bound (both < 60%) |
| **Memory latency / staging** | `smsp__pcsamp_warps_issue_stalled_long_scoreboard` | Increase async pipeline stages (`cp.async` / TMA), issue loads earlier, improve L2 tile swizzling |
| **Shared memory / MIO** | `smsp__pcsamp_warps_issue_stalled_short_scoreboard`, `..._mio_throttle`, shared bank conflict counters | Apply CuTe `Swizzle<B,M,S>` (`128B` swizzle for TMA/WGMMA/ldmatrix), widen vector access (`128-bit`) |
| **Synchronization / barriers** | `smsp__pcsamp_warps_issue_stalled_barrier`, `..._wait` (`_wait` denotes fixed-latency execution dependencies; check PC-sampled instructions) | Replace block-wide `__syncthreads()` with per-stage `mbarrier` / named barriers; pair with `%globaltimer` trace |
| **Tensor Core / math pipe** | `smsp__pcsamp_warps_issue_stalled_math_pipe_throttle`, `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active` | Good when high; check epilogue overhead, cluster multicast (`.cta_group::2`), or block-scaled precision |
| **Occupancy & local/spill traffic** | `launch__registers_per_thread`, `launch__shared_mem_per_block_dynamic`, `l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum` / `_st.sum` | Local sectors include unpromoted local arrays as well as spills; confirm `-Xptxas -v` spill bytes (`0 bytes spill stores/loads`) and SASS `STL`/`LDL` (`cuobjdump --dump-sass` or `nvdisasm` on an extracted `.cubin`), then tune tile size or `setmaxnreg` |

### Architecture-aware NCU interpretation (`sm_90` / `sm_100` / `sm_103` / `sm_120`)

Hardware counters mean different things depending on whether accumulators live in the register file (`sm_90`, `sm_120`) or in dedicated TMEM (`sm_100`, `sm_103`):

- **`sm_90` / `sm_90a` (Hopper: WGMMA & `setmaxnreg` warp-group register balance):**
  - `wgmma.mma_async` (`sm_90a`, [9.7.17.5](ptx-docs/9-instruction-set/9.7.17.5-asynchronous-warpgroup-level-matrix-multiply-accumulate-operation-using-wgmma.mma_async-instruction.md)) holds accumulator fragments in the register file (RF). Always check `-Xptxas -v` spill counts alongside `l1tex__t_sectors_pipe_lsu_mem_local_op_{ld,st}.sum`; register spills or unpromoted local arrays severely stall the WGMMA pipeline.
  - In warp-specialized kernels using `setmaxnreg.{dec,inc}.sync.aligned.u32` (`cutlass::arch::warpgroup_reg_{dealloc,alloc}` in `cutlass/arch/reg_reconfig.h`, [9.7.21.5](ptx-docs/9-instruction-set/9.7.21.5-miscellaneous-instructions-setmaxnreg.md)), inspect `launch__registers_per_thread` alongside `smsp__pcsamp_warps_issue_stalled_barrier`. Producer (TMA) warpgroups must `.dec` early (typically 24 to 40 registers) so consumer (WGMMA) warpgroups can `.inc` (up to 232 to 256 registers) without blocking on the CTA register pool; persistent prolog stalls on `setmaxnreg.inc` PCs indicate an unbalanced CTA register budget.
- **`sm_100` / `sm_100f` / `sm_100a` (Blackwell Datacenter B100/B200) and `sm_103` / `sm_103f` / `sm_103a` (Blackwell Ultra B300/GB300):**
  - **TMEM / `tcgen05` math pipe utilization:** Accumulators reside in per-CTA TMEM (128 lanes x 512 columns x 32-bit, [9.7.18.1](ptx-docs/9-instruction-set/9.7.18.1-tensor-memory.md)), so high RF pressure on the MMA warp is rarely the limiter. Confirm SASS emits `UTCHMMA` / `UTCIMMA` / `UTCOMMA` / `UTCQMMA`, and inspect `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active` alongside PC-sampled warp stalls (`long_scoreboard` / `short_scoreboard` / `barrier` vs fixed-latency `wait`): low tensor-pipe activity paired with stalls on `tcgen05.wait::ld` / epilogue TMA store PCs signals TMEM drain serialization; split the 512 TMEM columns into multi-stage accumulator slices to overlap epilogue drain with the next tile's `tcgen05.mma`. On `sm_103a`, verify FP4 block-scaled kernels emit the `K = 96` `.kind::mxf4`/`.kind::mxf4nvf4` shapes ([9.7.18.2](ptx-docs/9-instruction-set/9.7.18.2-matrix-and-data-movement-shape.md)) and `tcgen05.ld.red` (`sm_103f`+, [9.7.18.8](ptx-docs/9-instruction-set/9.7.18.8-tensor-memory-and-register-loadstore-instructions.md)) where applicable.
  - **2-CTA (`.cta_group::2`) peer TMA / mbarrier stalls:** Under `.cta_group::2`, even and odd peer CTAs coordinate via shared cluster mbarriers (PTX allows the barrier in either peer CTA; CuTe's `SM100_TMA_2SM_LOAD` targets the pair's even rank `ctarank & ~1`). High `mbarrier.try_wait` PC stalls on the consumer MMA warp despite high DRAM/L2 throughput point to late TMA arrival from the peer CTA or asymmetric epilogue drain blocking `tcgen05.dealloc.cta_group::2`; confirm which rank lags using Section 1 (`%globaltimer` + `%cluster_ctarank`).
  - **CLC (`clusterlaunchcontrol.try_cancel`) dynamic tile-stealing balance & termination:** Persistent kernels on `sm_100`/`sm_103` (and `sm_120`, with `.multicast::cluster::all` on `sm_100f`/`a` and `sm_120f`/`a`, [9.7.15.18](ptx-docs/9-instruction-set/9.7.15.18-parallel-synchronization-and-communication-instructions-clusterlaunchcontrol.try_cancel.md)) prefetch a 16-byte opaque cancellation response into SMEM while computing the current tile. The scheduler must wait on the mbarrier, query `clusterlaunchcontrol.query_cancel.is_canceled.pred.b128`, consume `get_first_ctaid` **only on success**, and terminate on failure (**issuing another `try_cancel` after observing failure is undefined behavior**). High `mbarrier.try_wait` stalls on the scheduler warp mean `try_cancel` was issued too late to hide latency; persistent SM-level duration skew in the tail wave indicates coarse tile granularity or varlen work skew.
- **`sm_120` / `sm_120f` / `sm_120a` (Blackwell GeForce / RTX PRO Workstation: warp-level MMA occupancy ceiling without TMEM):**
  - `sm_120` has no TMEM and no `tcgen05`; matrix math uses warp-level `mma.sync.aligned` (unscaled `.kind::f8f6f4`; block-scaled `.kind::mxf8f6f4` `1X` `ue8m0`, dense `.kind::mxf4` `2X` `ue8m0`, and dense `.kind::mxf4nvf4` `2X`/`4X` `ue8m0` or `4X` `ue4m3` on `sm_120f`/`sm_120a`, plus sparse `mma.sp` FP4 on `sm_120a`; `cute/arch/mma_sm120.hpp`, [9.7.16.5](ptx-docs/9-instruction-set/9.7.16.5-matrix-multiply-accumulate-operation-using-mma-instruction.md)).
  - Because `A`/`B`/`C`/`D` fragments and scale metadata stay in the RF and SMEM, diagnose **register and SMEM occupancy ceilings** first (`launch__registers_per_thread`, `launch__shared_mem_per_block_dynamic`, `sm__warps_active.avg.pct_of_peak_sustained_active`, `-Xptxas -v` spill bytes, and `l1tex__t_sectors_pipe_lsu_mem_local_op_{ld,st}.sum`). Low active warps per SM exposes `..._long_scoreboard` and `..._short_scoreboard` (`ldmatrix` / SMEM) latency; shrink tile dimensions, reduce pipeline stage count, or rebalance warp roles with `setmaxnreg` (supported on `sm_120a`/`sm_120f`+) to eliminate spills and restore occupancy.

For automated multi-report diffing when an `ncu-report-skill` checkout is available, see [external-tools.md](../../tilelang-optimization-loop/references/external-tools.md).

---

## 3. Nsight Systems (`nsys`), NVTX 3, and PDL stream overlap

Use `nsys` + header-only NVTX 3 (`<nvtx3/nvToolsExt.h>`, or `torch.cuda.nvtx.range_push`/`range_pop` in Python) to verify multi-kernel launch gaps, CUDA Graph replay, concurrent compute + `NCCL` collective streams, and same-stream Programmatic Dependent Launch (PDL) overlap:

```cpp
#include <nvtx3/nvToolsExt.h>

struct NvtxRange {
    explicit NvtxRange(const char* name) { nvtxRangePushA(name); }
    ~NvtxRange() { nvtxRangePop(); }
    NvtxRange(const NvtxRange&) = delete;
    NvtxRange& operator=(const NvtxRange&) = delete;
};
```

```bash
nsys profile --trace=cuda,nvtx --sample=none -o runs/timeline python step_bench.py
nsys stats --report cuda_gpu_kern_sum,nvtx_sum runs/timeline.nsys-rep
```

### Multi-stream compute + communication overlap

When verifying communication-computation overlap (for example, `SharedExpert` or local GEMMs overlapping `all_to_all` / `all_gather` / `reduce_scatter`), confirm on the `nsys` timeline that the compute kernel and `ncclDevKernel_*` occupy **distinct non-blocking CUDA streams** concurrently and that SM reservation by NCCL does not starve the compute grid.

### Checking PDL (`cudaLaunchAttributeProgrammaticStreamSerialization`) head-tail overlap

On `sm_90`, `sm_100`, `sm_103`, and `sm_120`, Programmatic Dependent Launch lets a dependent kernel's prolog overlap the prerequisite kernel's epilogue on the **same CUDA stream** ([group__cudart__types.md](cuda-runtime-docs/modules/group__cudart__types.md), [group__cudart__execution.md](cuda-runtime-docs/modules/group__cudart__execution.md), [9.7.15.14](ptx-docs/9-instruction-set/9.7.15.14-parallel-synchronization-and-communication-instructions-griddepcontrol.md)):
1. Launch the dependent secondary kernel via `cudaLaunchAttributeID::cudaLaunchAttributeProgrammaticStreamSerialization` (`programmaticStreamSerializationAllowed = 1`) on `cudaLaunchKernelEx`. For cross-stream events, attach `cudaLaunchAttributeProgrammaticEvent` to the producer + event wait; for CUDA Graphs, add a `cudaGraphDependencyTypeProgrammatic` edge from outgoing port `cudaGraphKernelNodePortProgrammatic` (fires after every producer CTA triggers or exits; `cudaGraphKernelNodePortLaunchCompletion` is also legal on programmatic edges, but fires as soon as all producer blocks begin executing, potentially before any producer release fence, so under `LaunchCompletion` all reads of producer output must occur after `cudaGridDependencySynchronize()` or independent synchronization).
2. In the prerequisite kernel, call `cudaTriggerProgrammaticLaunchCompletion()` (`griddepcontrol.launch_dependents`; `cutlass::arch::launch_dependent_grids()` in `cutlass/arch/grid_dependency_control.h`) from every CTA once tail work begins. (Add a release fence before the trigger only if dependent CTAs read prerequisite data *before* `griddepcontrol.wait`; for reads *after* `griddepcontrol.wait`, the wait itself guarantees completion and memory visibility.)
3. In the dependent kernel, run independent setup/prefetch first, then call `cudaGridDependencySynchronize()` (`griddepcontrol.wait`) before reading prerequisite outputs. Note that `cutlass::arch::wait_on_dependent_grids()` compiles to a **no-op** unless **both** `CUTLASS_ENABLE_GDC_FOR_SM90` / `CUTLASS_ENABLE_GDC_FOR_SM100` **and** an accelerated/family target macro (`-arch=sm_90a`, `sm_100a`/`f`, `sm_103a`/`f`, `sm_120a`/`f`) are active (`cutlass::arch::IsGdcGloballyEnabled == true`); on plain baseline `sm_90`/`sm_100`/`sm_103`/`sm_120` builds it is still elided, so call `cudaGridDependencySynchronize()` directly or `static_assert(cutlass::arch::IsGdcGloballyEnabled)`!

Inspect the CUDA HW kernel row in `nsys` for consecutive same-stream launches:
- **Working overlap:** The dependent kernel bar starts **before** the prerequisite kernel bar ends (head-tail overlap on the same stream), reducing end-to-end wall time compared to default stream serialization.
- **No overlap (hard serialized boundary):** Check that (a) `cudaLaunchAttributeProgrammaticStreamSerialization` is set on the secondary launch, (b) every CTA of the prerequisite grid executes `griddepcontrol.launch_dependents` (or exits), (c) CUTLASS compile flags enable GDC (`CUTLASS_ENABLE_GDC_FOR_SM90` / `CUTLASS_ENABLE_GDC_FOR_SM100`), and (d) the prerequisite's tail wave frees enough SMs, registers, and SMEM for secondary CTAs to co-schedule.
- **Overlap hurts latency:** Triggering `griddepcontrol.launch_dependents` too early lets secondary CTAs steal SM/L2/DRAM resources from the prerequisite's mainloop; move the trigger closer to the epilogue drain and re-compare total pair duration in `nsys stats`.
