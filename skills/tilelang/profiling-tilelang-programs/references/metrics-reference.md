# Measurement Scopes, Throughput Formulas, and Static Analysis Limits

## Declare the Measurement Scope

| Scope | What must be inside the timed callable |
| --- | --- |
| Isolated kernel launch | Preallocated inputs and outputs; state whether L2 is flushed (`cache_size=256`) or hot (`cache_size=0`) |
| User-visible operator | Output allocation (`T.empty` / `torch.empty`), prologue zeroing/reset, layout conversion, and all sub-launches |
| CUDA graph replay | Graph capture performed ahead of timing (`backend="cudagraph"`); mutable/atomic state reset inside the graph if required |
| End-to-end fwd / fwd+bwd | Complete forward/backward dispatch, grad allocation/zeroing, and real stream dependencies |

Keep compilation and autotuning outside steady-state latency numbers. Check time units before converting: `do_bench` takes `ms` budgets and returns **`ms`**, whereas `torch.profiler` and Chrome/Perfetto traces report **`us`**. Never sum a host/NVTX annotation range with its nested GPU kernel, and never sum concurrent multi-stream kernel durations as wall-clock latency.

## Throughput and Effective Bandwidth Formulas

Given `latency_ms` from `do_bench(..., return_mode="median")`:

```python
# Standard dense GEMM (M, K) @ (K, N) -> (M, N): 2*M*N*K FLOPs
gemm_tflops = (2 * M * N * K) / (latency_ms * 1e-3) * 1e-12

# FlashAttention forward (batch B, heads H, seq_q Sq, seq_kv Skv, head_dim D):
attn_flops = 4 * B * H * Sq * Skv * D          # causal square (Sq == Skv): divide by 2
attn_tflops = attn_flops / (latency_ms * 1e-3) * 1e-12

# Effective memory bandwidth from mandatory logical bytes read + written once:
# Example: fp16 [M, N] row-reduce -> fp32 [M] output => logical_bytes = 2*M*N + 4*M
# Example: 1-to-1 tensor copy of B bytes => logical_bytes = 2*B (read + write)
effective_gb_s = logical_bytes / (latency_ms * 1e-3) * 1e-9
```

Count input and output element sizes explicitly (e.g., fp16 `[M, N]` read + fp32 `[M]` write -> `logical_bytes = 2 * M * N + 4 * M`). State clearly that `logical_bytes` is the algorithmic minimum traffic—tile re-reads across CTAs, L2 misses, and register spills increase physical DRAM bytes (measure physical sectors in `ncu` via [profiling-and-globaltimer.md](../../../cuda_skill/references/profiling-and-globaltimer.md)).

## `tilelang.tools.Analyzer` Pitfall on Hopper (`sm_90`) and Blackwell (`sm_100+`)

```python
from tilelang.tools import Analyzer
from tilelang.carver.arch import CUDA

res = Analyzer.analysis(matmul_factory.get_tir(M, N, K), CUDA("cuda"))
# res.total_flops, res.total_global_bytes, res.expected_tflops, res.estimated_time
```

> **Warning — do NOT use `Analyzer` time/roofline estimates on Hopper or Blackwell:**
> 1. `tilelang.tools.Analyzer` hardcodes `ARCH_CONFIGS = {"80", "86", "89"}` using **FP32 CUDA-core clocks**, not Tensor Core throughput.
> 2. On **all Hopper (`sm_90` / `sm_90a`) and Blackwell (`sm_100+`) GPUs**, `arch_key` is absent from `ARCH_CONFIGS`, so `Analyzer` returns **`expected_tflops = None`** and sets **`estimated_time = mem_time`**, silently ignoring all compute time!
> 3. Even for `total_flops` and `total_global_bytes`, `Analyzer` only counts `tl.gemm` and global `tl.copy` nodes across `blockIdx.x * blockIdx.y` (omitting `blockIdx.z`, direct `BufferLoad`/`BufferStore`, and elementwise/reduction FLOPs).

Instead of relying on `Analyzer.estimated_time`, compute explicit algorithmic FLOPs and logical bytes against `do_bench` measurements, or model multi-level traffic, Tensor Core compute, and roofline bounds with [TileFoundry analyze](../../../designing-with-tilefoundry/SKILL.md).

## Diagnosing Surprising Measurements

- **Suspiciously sub-microsecond `wall` latency**: `do_bench(..., backend="wall")` was called without `device="cuda"`, timing async host launch instead of GPU execution.
- **First-sample spike or drift**: verify warmup covered lazy compilation (including backward) and check GPU clock locking / thermal throttling or competing processes.
- **Atomic/in-place accumulation benchmark drift**: verify repeated benchmark calls are not accumulating `Inf`/`NaN` or skipping a mandatory zeroing step that the reference performs.
