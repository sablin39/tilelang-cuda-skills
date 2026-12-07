# Microbenchmark Calibration for Cost Models and Candidate Ranking

Collect small, targeted device probes only for the hardware rates that can flip a tiling, staging, or occupancy decision in [cost-model.md](../../../tilelang-optimization-loop/references/cost-model.md). Do not treat datasheet peaks or Wiki summaries as achieved rates on the active SKU.

Note that the starting probes bundled with `cost-model.md` (`stream_sweep.py` and `gemm_fit.py`) measure whole-device copy GB/s against offered grid size and complete single-CTA load+GEMM+store kernels with hot buffer reuse (no L2 flush). Extend them with the cold- vs. hot-L2 and per-mechanism probes below whenever cache regime, dependent-load latency, or async staging depth drives candidate selection.

## Calibration Contract

1. **Pin environment facts**: record GPU name/UUID, SM arch and SM count, L2 size, driver/CUDA/TileLang versions, power/clock state, MIG/MPS status, and competing GPU load. Never alter clocks or evict other workloads unprompted; flag contention if present.
2. **Match the kernel's exact mechanism**: match dtype, alignment, vector width, stride, copy path (`cp.async` vs. TMA vs. predicated `ldg`), MMA shape/accum dtype, and CTA thread/register/smem footprint. Verify via `get_kernel_source()` and `--ptxas-options=--verbose` that dead-code elimination did not strip the probed op.
3. **Separate cold-L2 (`cache_size=256`) from hot-L2 (`cache_size=0`)**: default `do_bench` flushes a 256 MB buffer before every sample (DRAM-streaming regime). Measure L2-resident tiles explicitly with `cache_size=0` and working sets swept below, near, and above physical L2 capacity.
4. **Report distribution, not a single mean**: use `return_mode="median"` or `quantiles=[0.2, 0.5, 0.8]` across interleaved independent batches.

## Runnable Cold-L2 vs. Hot-L2 `do_bench` Calibration Snippet

```python
import torch
import tilelang
import tilelang.language as T
from tilelang.profiler import do_bench

@tilelang.jit(out_idx=[-1])
def copy_1d(N: int, block: int = 1024):
    @T.prim_func
    def main(src: T.Tensor((N,), T.float16), dst: T.Tensor((N,), T.float16)):
        with T.Kernel(T.ceildiv(N, block), threads=256) as bx:
            for i in T.Parallel(block):
                if bx * block + i < N:
                    dst[bx * block + i] = src[bx * block + i]
    return main

N = 8 * 1024 * 1024  # 16 MiB per tensor (32 MiB read+write total, fits modern L2 when hot)
kern, x = copy_1d(N), torch.randn(N, device="cuda", dtype=torch.float16)
_ = kern(x); torch.cuda.synchronize()
cold_ms = do_bench(lambda: kern(x), backend="event", cache_size=256, return_mode="median")
hot_ms  = do_bench(lambda: kern(x), backend="event", cache_size=0,   return_mode="median")
rw_bytes = 2 * x.numel() * x.element_size()
print(f"Cold L2 (DRAM): {rw_bytes / (cold_ms * 1e-3) / 1e9:.1f} GB/s | Hot L2: {rw_bytes / (hot_ms * 1e-3) / 1e9:.1f} GB/s")
```

## Probes by Model Term

| Model term | Controlled probe sweep | Validity check |
| --- | --- | --- |
| DRAM vs. L2 streaming | Read, write, and copy (`read + write` bytes); working sets `< L2`, `~ L2`, `>> L2`; `cache_size=256` vs. `0` | Distinguish `2 * N` copy bytes from `1 * N` read bytes; confirm `128B` coalesced sectors |
| Dependent-load latency | Pointer-chase permutation chain across L1, L2, and DRAM footprints | Write final sink value to global memory so PTXAS keeps the serial dependency chain |
| Async GMEM->SMEM staging | Match `cp.async` or TMA bytes/site, stage count (`num_stages`), and commit/wait distance | Include a mixed-pipeline control (one unprefetched critical operand) to verify exposed-stall sensitivity |
| Shared-memory service | Match swizzle / bank-stride pattern, vector width, and read/write ratio | Separate broadcast reads (fast) from multi-way bank conflicts and barrier wait time |
| Tensor Core / SFU throughput | Exact `T.gemm` MMA dtype/shape or `exp`/cast reduction loop across `K` trip counts | Subtract loop/epilogue intercept via `K` slope; check register spills first |
| Wave quantization & launch | Sweep grid around `k * num_SMs` (`event` vs. `cudagraph` vs. `wall` with `device="cuda"`) | Grid CTAs are offered work, not achieved residency; check occupancy ceilings via PTXAS/`ncu` |

## Recording Calibration Profiles for Search / Solvers

When feeding calibrated rates into [cost-model.md](../../../tilelang-optimization-loop/references/cost-model.md) or pruning scripts, persist raw batch distributions alongside a versioned manifest rather than bare fitted scalars:

| Record | Required fields |
| --- | --- |
| `device` | GPU UUID/SKU, SM capability & count, L2 capacity, driver/CUDA/TileLang versions, clock/MIG/MPS state |
| `probe` | Access-site ID, mechanism (`cp.async`, TMA, WGMMA, vector `ldg`), dtype, alignment, stage slots & wait distance |
| `resources` | Grid, CTA threads, PTXAS registers/smem/spills, source & generated-CUDA hashes |
| `observation` | Cache regime (`cold_256mb` vs. `hot_0mb`), `backend`, batch p20/p50/p80 in integer nanoseconds, byte/FLOP formula |
| `applicability` | Valid shape/occupancy/cache domain, provenance (`measured` vs. `queried`/`vendor`), and invalidation triggers |

- **Slope vs. intercept**: for short tiles or single-CTA MMA probes, sweep 2–4 inner-loop `K` trip counts and fit the per-iteration slope so launch and epilogue overhead are not misattributed to Tensor Core throughput:

```python
# Fit per-K-tile service time by differencing two K depths at identical CTA occupancy:
ms_k1 = do_bench(lambda: gemm_k1(a1, b1), backend="event", return_mode="median")
ms_k4 = do_bench(lambda: gemm_k4(a4, b4), backend="event", return_mode="median")
per_ktile_ms = (ms_k4 - ms_k1) / 3  # excludes launch + epilogue store intercept
```
- **Holdout discipline**: validate fitted coefficients on held-out tile families, wave-boundary sizes, and paired kernels with identical FLOPs/bytes but different staging depth—rank by top-candidate recall and selection regret, not fit residual alone.
- **Invalidation**: re-run affected probes whenever compiler version, copy/MMA lowering path, or register/smem occupancy tier changes, and link artifacts in [stage-handoff.md](../../../tilelang-optimization-loop/references/stage-handoff.md).
