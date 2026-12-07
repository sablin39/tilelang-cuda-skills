---
name: profiling-tilelang-programs
description: Measure TileLang kernel and workflow performance, choose benchmark or timeline tools, and compare implementations fairly. Use for latency, throughput, profiler selection, and establishing optimization baselines on TileLang-generated code; use the cuda skill for hand-written CUDA C++ sources.
---

# Profiling TileLang Programs

Fix the measurement scope before timing (isolated kernel launch, full operator with output allocation/zeroing, CUDA graph replay, or end-to-end forward+backward), validate numerical correctness first, and record shapes, dtypes, strides, device SKU, `backend`, `cache_size`, and `return_mode`.

## Tool Selection

| Goal | Tool | What it measures and when to use it |
| --- | --- | --- |
| Steady-state device kernel latency | `do_bench(..., backend="event", return_mode="median")` | CUDA event elapsed time (`ms`) with 256 MB L2 flush between samples by default |
| Launch-free replay floor | `do_bench(..., backend="cudagraph", return_mode="median")` | CUDA graph replay (`ms`) for capture-safe callables without dynamic host sync |
| Host + launch + sync latency (or MPS wall time) | `do_bench(..., backend="wall", device="cuda", return_mode="median")` | Synchronized host wall-clock (`ms`) per sample without L2 flushing |
| PyTorch op attribution, gaps, & memory | [`torch.profiler`](../torch-profiling-tilelang-programs/SKILL.md) | CPU/GPU timeline, `torch.compile` baseline correlation, and CUDA allocator snapshots |
| Intra-kernel warp phase latency | [IKET](references/iket-profiling.md) (`tilelang.tools.cuda.iket`) | Named warp-level ranges, markers, and 32-bit payloads exported to Perfetto |
| Multi-stream system timeline or hardware counters | [`nsys` / `ncu`](../../cuda_skill/references/profiling-and-globaltimer.md) | System-wide stream/NVTX timeline (`nsys`) and per-kernel stall/memory/pipe counters (`ncu`) |
| Cold- vs. hot-L2 & cost-model rates | [Microbenchmark calibration](references/microbenchmark-calibration.md) | Matched bandwidth/MMA/latency probes for [cost-model](../../tilelang-optimization-loop/references/cost-model.md) ranking |

For compiler-derived buffer liveness and PTXAS register/spill counts, see [buffer-lifetime-analysis.md](../debugging-tilelang-programs/references/buffer-lifetime-analysis.md). For TFLOPS, effective GB/s, and why `tilelang.tools.Analyzer` under-models Hopper/Blackwell, read [metrics-reference.md](references/metrics-reference.md).

## Benchmarking with `tilelang.profiler.do_bench`

### Critical `do_bench` Contracts and Traps

| Parameter | Default | Behavior and pitfall |
| --- | --- | --- |
| `backend` | `"event"` | `"event"`, `"cupti"`, `"cudagraph"`, `"wall"`, `"msprof"`, `"msprof_detail"`; never mix across one table |
| `device` | `None` | **Required on `backend="wall"`** (`device="cuda"` / `device=0` / `"mps:0"`); `None` times async host launch only! |
| `cache_size` | `256` (MB) | Flushes L2 before every `"event"` / `"cupti"` / `"cudagraph"` sample; set `0` on standalone `do_bench` for hot L2 (`"wall"` never flushes; `Profiler.do_bench` omits `cache_size`) |
| `return_mode` | `"mean"` | Defaults to `"mean"` on both `do_bench` and `Profiler.do_bench`; pass `return_mode="median"` explicitly |
| `quantiles` | `None` | Pass `quantiles=[0.2, 0.5, 0.8]` to inspect p20/p50/p80 spread when comparing close candidates |
| `warmup`, `rep` | `25`, `100` | Time budgets in **milliseconds** (not iteration counts) |
| `_n_warmup`, `_n_repeat` | `0`, `0` | Iteration overrides on standalone `do_bench` (spelled `n_warmup`, `n_repeat` on `Profiler.do_bench`) |
| `early_stop_baseline` | `None` | Skips full `rep` timing and returns early if the 5-run initial estimate (`ms`) exceeds this threshold |

When benchmarking on multi-GPU hosts, pass `device=gpu_idx` (or run under `CUDA_VISIBLE_DEVICES=<id>`) so events, streams, and L2 flush buffers stay bound to the target device. In `pytest`-gated agent harnesses where arbitrary standalone Python scripts are restricted, invoke `do_bench` directly inside `pytest -s` test functions.

### Lazy `JITKernel` vs. Eager `@tilelang.jit` Benchmarking

Warm **both** the TileLang callable and the reference implementation before timing so JIT compilation, cuBLAS handle init, and allocator growth stay out of measurements:

```python
import torch
from tilelang.profiler import do_bench

# 1. Lazy @tilelang.jit: factory(...) returns a compiled JITKernel
kernel = matmul_factory(M, N, K, 128, 128, 32)
ref = lambda: a @ b
torch.testing.assert_close(kernel(a, b), ref(), rtol=1e-2, atol=1e-2)

for _ in range(10):
    kernel(a, b)
    ref()
torch.cuda.synchronize()

tl_ms = do_bench(lambda: kernel(a, b), warmup=25, rep=100, backend="event", return_mode="median")
ref_ms = do_bench(ref, warmup=25, rep=100, backend="event", return_mode="median")
wall_ms = do_bench(lambda: kernel(a, b), backend="wall", device="cuda", return_mode="median")
print(f"event: {tl_ms:.3f} ms vs ref {ref_ms:.3f} ms ({ref_ms / tl_ms:.2f}x) | wall: {wall_ms:.3f} ms")
```

For **eager** `@tilelang.jit` functions (where `eager_fn(a, b)` dispatches on tensor shapes and launches directly) or `Profiler` helpers with dynamic symbolic shapes:

```python
# Eager @tilelang.jit — warm once to populate the in-memory dispatch cache, then benchmark:
_ = eager_fn(a, b)
torch.cuda.synchronize()
eager_ms = do_bench(lambda: eager_fn(a, b), warmup=25, rep=100, return_mode="median")

# Obtain a JITKernel from eager @tilelang.jit via .compile(...) when using get_profiler():
profiler = eager_fn.compile(a, b).get_profiler()
prof_ms = profiler.do_bench(input_tensors=[a, b], return_mode="median")

# Symbolic-shape lazy kernel with auto-supplied tensors:
sym_ms = sym_kernel.get_profiler().do_bench(
    dynamic_symbolic_constraints={"M": M, "N": N, "K": K},
    return_mode="median",
)
```

If the kernel mutates or atomically accumulates into an output tensor, zero/reset that buffer appropriately for correctness checks and state explicitly whether reset cost is inside or outside the timed callable:

```python
# Operator-scope timing when prologue zeroing belongs to the user-visible op:
def atomic_splitk_op():
    out.zero_()
    splitk_kernel(a, b, out)

p20_ms, p50_ms, p80_ms = do_bench(
    atomic_splitk_op,
    warmup=25,
    rep=100,
    backend="event",
    quantiles=[0.2, 0.5, 0.8],
)
```

## Deeper Attribution: In-Kernel Phases and Hardware Counters

- **Warp-level phase timing inside a TileLang CUDA kernel**: use `iket.session`, `iket.range`, and `iket.mark` in [iket-profiling.md](references/iket-profiling.md) (collect baseline latencies separately without instrumentation).
- **Nsight Systems (`nsys`), Nsight Compute (`ncu`), and `%globaltimer` traces**: follow the canonical collection commands, section filters, and stall-counter interpretation in [profiling-and-globaltimer.md](../../cuda_skill/references/profiling-and-globaltimer.md), and cross-check Hopper/Blackwell hardware mechanisms via [kernelwiki.md](../../tilelang-optimization-loop/references/kernelwiki.md).

When participating in [tilelang-optimization-loop](../../tilelang-optimization-loop/SKILL.md), record findings using [stage-handoff.md](../../tilelang-optimization-loop/references/stage-handoff.md).
