# Profiling CUDA / CuTe C++: `%globaltimer` Perfetto Traces, NCU, and Nsys

Select the lightest profiling tool that answers the active bottleneck question, and always record final latency numbers from **uninstrumented** binaries.

| Question | Tool |
| --- | --- |
| Which warp role (TMA load vs MMA vs epilogue) stalls, or which SM/CTA creates a tail bubble? | **`%globaltimer` + `%smid` in-kernel trace** → Perfetto `.json` (Section 1) |
| Which hardware unit, memory level, bank conflict, or SASS stall counter limits the kernel? | **Nsight Compute (`ncu`)** with `-lineinfo` (Section 2) |
| Are multi-stream compute and communication (`NCCL` / `Reshard`) or back-to-back launches overlapping? | **Nsight Systems (`nsys`) + NVTX 3** (Section 3) |

---

## 1. Zero-dependency in-kernel warp timeline tracing (`%globaltimer` → Perfetto)

NVIDIA does not ship a public C++ IKET header in CUTLASS. In native CUDA and CuTe C++, use the hardware-synchronized nanosecond `%globaltimer` and `%smid` registers from one elected lane per warp, gated behind `#ifdef ENABLE_KERNEL_TRACE` so production builds incur zero overhead.

### Device header (`kernel_trace.cuh`)

```cpp
#pragma once
#include <stdint.h>

struct __align__(16) KernelTraceSpan {
    uint64_t start_ns;
    uint32_t dur_ns;
    uint16_t smid;
    uint16_t warp_id;
    uint16_t block_id;
    uint16_t tag;
};

#ifdef ENABLE_KERNEL_TRACE
__device__ __forceinline__ uint64_t read_globaltimer_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ uint16_t read_smid() {
    uint32_t s;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
    return static_cast<uint16_t>(s);
}

__device__ __forceinline__ bool trace_leader_lane() {
    return (threadIdx.x & 31) == 0;  // or cute::elect_one_sync() inside uniform warp scope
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
                read_smid(),
                static_cast<uint16_t>(threadIdx.x >> 5),
                static_cast<uint16_t>(blockIdx.x),
                tag,
            };
        }
    }
};
#define KERNEL_TRACE_SPAN(buf, cnt, cap, tag_id) \
    WarpPhaseTimer _trace_guard_##__LINE__((buf), (cnt), (cap), (tag_id))
#else
#define KERNEL_TRACE_SPAN(buf, cnt, cap, tag_id) ((void)0)
#endif
```

> **Tip**: If high-frequency inner loops make `atomicAdd(counter, 1u)` perturb timing, partition `buf` statically per `(blockIdx.x * warps_per_block + warp_id) * MAX_EVENTS_PER_WARP` and keep a register `local_idx++` per warp for zero atomic traffic.

### Host exporter to Chrome Trace / Perfetto JSON

Allocate `spans = torch.empty((cap, 24), dtype=torch.uint8, device="cuda")` (since `sizeof(KernelTraceSpan) == 24`, or align to 32 bytes / unpack with `numpy.frombuffer`) and `count = torch.zeros(1, dtype=torch.int32, device="cuda")`, run **one** warmed launch, synchronize, and export:

```python
import json, struct
from pathlib import Path

SPAN_FMT = "<QIHHHH4x"  # matches __align__(16) KernelTraceSpan (24 bytes padded to 32 bytes)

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
            "tid": f"Warp {warp_id:02d} ({role_names.get(warp_id, 'worker')})",
            "args": {"block": block_id},
        }
        for start_ns, dur_ns, smid, warp_id, block_id, tag in spans
    ]
    Path(out_path).write_text(json.dumps({"traceEvents": events}))
```

Open `out_path` in `ui.perfetto.dev` (or analyze programmatically in Python) to measure:
1. **Producer-consumer bubbles**: gap between TMA `mbarrier` wait start and completion on MMA warps, or TMEM/epilogue wait gaps.
2. **Pipeline overlap**: whether TMA load spans overlap `wgmma`/`tcgen05` compute spans on the same SM.
3. **Wave quantization & load-balance tail**: makespan spread across SMs in the final wave.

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
| **Synchronization / barriers** | `smsp__pcsamp_warps_issue_stalled_barrier`, `..._wait` | Replace block-wide `__syncthreads()` with per-stage `mbarrier` / named barriers; pair with `%globaltimer` trace |
| **Tensor Core / math pipe** | `smsp__pcsamp_warps_issue_stalled_math_pipe_throttle`, `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active` | Good when high; check epilogue overhead, cluster multicast (`2-CTA`), or block-scaled precision |
| **Occupancy & register spills** | `launch__registers_per_thread`, `launch__shared_mem_per_block_dynamic`, `l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum` / `_st.sum` | Eliminate non-zero local-memory spill sectors (`-Xptxas -v`), tune tile size or warp-role register budgets (`setmaxnreg`) |

For automated multi-report diffing when an `ncu-report-skill` checkout is available, see [external-tools.md](../../tilelang-optimization-loop/references/external-tools.md).

---

## 3. Nsight Systems (`nsys`) and NVTX 3 stream overlap

Use `nsys` + header-only NVTX 3 (`<nvtx3/nvToolsExt.h>`, or `torch.cuda.nvtx.range_push`/`range_pop` in Python) to verify multi-kernel launch gaps, CUDA Graph replay, and concurrent compute + `NCCL` collective streams:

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

When verifying communication-computation overlap (e.g., `SharedExpert` or local GEMMs overlapping `all_to_all` / `all_gather` / `reduce_scatter`), confirm on the `nsys` timeline that the compute kernel and `ncclDevKernel_*` occupy **distinct non-blocking CUDA streams** concurrently and thatSM reservation by NCCL does not starve the compute grid.
