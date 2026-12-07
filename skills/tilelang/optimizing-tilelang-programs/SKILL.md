---
name: optimizing-tilelang-programs
description: Tune a correct TileLang kernel using measured bottlenecks, tile sizes, layouts, pipelining, fusion, and autotuning. Use when improving kernel performance; use profiling to establish measurements and debugging to resolve incorrect output.
---

# Optimizing TileLang Programs

Lock down a validated baseline at production shapes, dtypes, strides, target, and
execution backend before tuning. Record the benchmark harness (`event`, `cupti`,
or `cudagraph`), cache-flush settings, and whether output allocation or type
casts sit inside the timed region; see
[profiling-tilelang-programs](../profiling-tilelang-programs/SKILL.md) and
[metrics-reference.md](../profiling-tilelang-programs/references/metrics-reference.md).

## Map measured bottlenecks to TileLang knobs

Consult [api-quick-reference.md](../writing-tilelang-kernels/references/api-quick-reference.md) (in [writing-tilelang-kernels](../writing-tilelang-kernels/SKILL.md)) for exact `T.*` and `PassConfigKey` signatures when applying these schedule levers:

| Measured diagnosis | Concrete TileLang knob | What to verify in lowering / profile |
| --- | --- | --- |
| L2 cache thrashing / partition camping across CTAs | `T.use_swizzle(panel_size=8, order="row")` (`"column"`, `"mlx"`) or `T.PersistentTileScheduler` | Higher L2 hit rate without wave-tail regression |
| Narrow-M or narrow-N GEMM warp underutilization | `T.gemm(..., policy=T.GemmWarpPolicy.FullRow)` or `FullCol` (vs default `Square`) | Fewer idle warps per CTA and cleaner fragment shapes |
| Uncoalesced SIMT global accesses or synchronous global->shared copies outside pipelines | `T.Parallel(..., coalesced_width=..., prefer_async=True)` and `T.copy(..., coalesced_width=...)` | Vectorized `ldg128`/`ldg256` or `cp.async` in `kernel.get_kernel_source()` |
| Suboptimal TMA / cache residency on specific operands | `T.copy(..., eviction_policy="evict_first"\|"evict_last"\|"evict_normal", prefer_instruction="tma"\|"cp_async"\|"sync", disable_tma=True)`, `T.prefetch_l2`, `T.annotate_l2_hit_ratio` | Emitted PTX cache hints / TMA vs SIMT instructions per operand |
| Poor global<->fragment vectorization from free layout inference | `pass_configs={tilelang.PassConfigKey.TL_LAYOUT_COST_MODEL: "io-aware"}` (or `TILELANG_LAYOUT_COST_MODEL=io-aware`) | Wider global load/store vector width vs default `"register-count"` |
| Register spills (`local` memory traffic) or low SM occupancy | Smaller tile / fewer stages, `T.annotate_min_blocks_per_sm(n)`, `pass_configs={tilelang.PassConfigKey.TL_PTXAS_REGISTER_USAGE_LEVEL: level}` (`0..10`) | Zero `lmem` spills in `ptxas` output; inspect [buffer-lifetime-analysis.md](../debugging-tilelang-programs/references/buffer-lifetime-analysis.md) |
| Exposed global-to-shared memory latency / memory-wait stalls | `T.Pipelined(..., num_stages=2..4)`, `"role_based"` auto warp specialization, or `T.WSSchedule` ([pipeline-and-layouts.md](references/pipeline-and-layouts.md)) | Multi-versioned SRAM/TMEM buffers and overlapped producer/consumer warps |
| Wave quantization / CTA tail idle time | `T.PersistentTileScheduler(m_blocks, n_blocks, swizzle_size=...)` with SM-sized grid | Even work per SM and amortized prologue/epilogue |
| Inter-kernel launch bubbles between dependent operators | Epilogue fusion in-register, or SM90+ Programmatic Dependent Launch (`T.pdl_trigger()` in upstream kernel + `T.pdl_sync()` in downstream kernel) | Reduced inter-kernel gap on Nsight / PyTorch timeline |
| Redundant global memory round-trips across ops | Fuse elementwise/reduction epilogues before global writeback; model rival splits in [designing-with-tilefoundry](../../designing-with-tilefoundry/SKILL.md) | Lower DRAM bytes moved per call |

Test one mechanism at a time when diagnosing a bottleneck; vary coupled tile
dimensions (`block_M`, `block_N`, `block_K`, `num_stages`, `threads`) together
inside a bounded autotune sweep.

## Bounded search, pipelines, and cost pruning

- **Autotuning & parallel compilation:** follow
  [autotuning-guide.md](references/autotuning-guide.md) for lazy and eager
  `@tilelang.autotune`, `do_not_specialize`, per-config `"pass_configs"`,
  `AutoTuner` cache-bypass rules, and process-parallel `par_compile`.
- **Pre-compile pruning & cost ranking:** filter illegal tile/shared-memory/warp
  combinations before invoking `nvcc` with
  [constraint-pruning.md](../../tilelang-optimization-loop/references/constraint-pruning.md)
  and rank candidates using calibrated rates from
  [cost-model.md](../../tilelang-optimization-loop/references/cost-model.md) and
  [microbenchmark-calibration.md](../profiling-tilelang-programs/references/microbenchmark-calibration.md).
- **Pipelines & warp specialization:** start with compiler-inferred
  `T.Pipelined(..., num_stages=N)`. Move to manual `stage`/`order` arrays,
  `"role_based"` auto warp specialization, or typed `T.WSSchedule` in
  [pipeline-and-layouts.md](references/pipeline-and-layouts.md) only when
  specialized TIR ([compiler-tools.md](../debugging-tilelang-programs/references/compiler-tools.md))
  shows unresolved stalls or barrier placement limits.

## Escalation to Pinned CuTe / CUTLASS C++

Escalate out of the TileLang DSL to hand-pinned CuTe / CUTLASS C++ when the
measured bottleneck requires hardware protocols that exceed TileLang's frontend
or layout-inference constraints — specifically custom warp-specialized
`mbarrier` phase protocols, fine-grained `tcgen05` / TMEM sub-column reuse,
Blackwell Cluster Launch Control (CLC) dynamic tile stealing, asymmetric 2-CTA
cooperative MMA pipelines, or ragged/grouped TMA descriptor updates.

When escalating:

1. Export the best validated TileLang candidate's CUDA source via
   `kernel.get_kernel_source()` as a structural seed, and query
   [KernelWiki](../../tilelang-optimization-loop/references/kernelwiki.md) for
   reference CUTLASS / CuTe idioms on SM90/SM100.
2. Hand off C++ authoring, `nvcc` build flags, `%globaltimer` phase attribution,
   and `compute-sanitizer` / Nsight verification to [cuda](../../cuda_skill/SKILL.md)
   ([cute-cutlass-cpp.md](../../cuda_skill/references/cute-cutlass-cpp.md) and
   [profiling-and-globaltimer.md](../../cuda_skill/references/profiling-and-globaltimer.md)).
3. Benchmark the C++ kernel in the exact same host harness against the TileLang
   baseline before promoting it.

## Completion

Return the winning source and configuration, correctness checks across production
and tail shapes, baseline vs candidate latencies under identical measurement
conditions, and rejected hypotheses (retaining the baseline if gains fall within
run-to-run noise).

When participating in [tilelang-optimization-loop](../../tilelang-optimization-loop/SKILL.md), return a bounded stage report following [stage-handoff.md](../../tilelang-optimization-loop/references/stage-handoff.md).
