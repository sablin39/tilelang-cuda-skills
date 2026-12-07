---
name: designing-with-tilefoundry
description: Author TileFoundry HIR, model baseline systems with opaque kernel modules, co-design fusion boundaries, forward-backward saved state, and communication-computation overlap, derive bounded subagent tasks for iterative kernel replacement, and verify TileLang or CuTe C++ runtime twins against the evaluator.
---

# Designing with TileFoundry

Use TileFoundry as the **system and semantic co-design plane** above executable GPU kernels:

- **Composite block, layer, or distributed training/inference step**: Represent existing PyTorch, `torch.compile`, or third-party kernels as **opaque `@module` boundaries** inside a transparent composite HIR graph. Audit static traffic, saved-state bytes, and explicit `Reshard` collectives to co-design fusion cuts, forward-backward state, and comm-comp overlap, then **iteratively swap** opaque modules into optimized **TileLang** or **pinned CuTe / CUTLASS C++** kernels.
- **Single fused operator**: Express exact mathematical semantics, memory placement, and CuTe layouts in HIR, check roofline/capacity trade-offs with `tilefoundry analyze`, and gate your executable kernel via a `@runtime.module` twin (`tilefoundry check`).

Do **not** use TileFoundry's internal `schedule` / `finalize` TIR lowering to emit production CUDA binaries. Treat the agent as the executable lowering glue: implement kernel boundaries in [TileLang](../tilelang/writing-tilelang-kernels/SKILL.md) (fast default) or [pinned CuTe / CUTLASS C++](../cuda_skill/SKILL.md) (`external/TileFoundry/third_party/cutlass/include`), and use TileFoundry to model, decompose, and numerically verify every swap.

For tuning an isolated kernel whose boundary and saved-state contract are already settled, go directly to [tilelang-optimization-loop](../tilelang-optimization-loop/SKILL.md) or [cuda](../cuda_skill/SKILL.md).

## Environment and CLI probes

TileFoundry ships as a pinned submodule at `external/TileFoundry` (bundling `third_party/cutlass` headers) and is installed into `<suite>/.venv` (or `--python <venv>/bin/python`) by `scripts/install-skills.sh`. Activate that environment's `bin/` on `PATH` and query the installed CLI directly:

```bash
tilefoundry --help
tilefoundry target list
tilefoundry spec
tilefoundry tutorial
tilefoundry analyze --help
tilefoundry autodiff --help
tilefoundry check --help
```

Primary installed specifications (`tilefoundry spec <topic>`):

- `hir` / `parser`: `@module`, `@func`, tensor annotations, `ConstTensor`, `ModuleList`.
- `terms` and `shard`: normative `unit`, `topology`, `mesh`, `placement`, CuTe `Layout(shape, stride)`, `Split`, `Broadcast`, `Partial("sum")`, and `Reshard`.
- `passes`: `differentiate`, `saved_values`, `@autodiff.register(Module)`, per-field tuple saving, and `--recompute` selectors.
- `analysis`: `compute-cost`, `memory`, `roofline`, and `performance` contracts.
- `evaluator` and `runtime`: reference evaluation, `ShardTensor` slicing, `@runtime.module` twins, and `tilefoundry check` predicates.

In `pytest`-gated harnesses where direct CLI subcommands are restricted, invoke the equivalent Python APIs (`analysis.check_program`, `analysis.analyze`, `differentiate.differentiate`, `differentiate.saved_values`, `evaluator.evaluate`) directly inside `pytest -s` tests.

## Author HIR: transparent composites around opaque kernels

Keep two `@module` roles distinct (see [codesign-and-subagent-tasks.md](references/codesign-and-subagent-tasks.md) for complete idioms):

1. **Opaque kernel `@module`s**: Wrap an atomic kernel launch (a PyTorch baseline op, a vendor kernel such as FlashAttention/cuBLAS, or a candidate TileLang/CuTe C++ kernel) around registered leaf `Op`(s) (`typeinfer`, `access.register_relation`, `cost.register`, `evaluator.register`). For training, attach a reverse-mode rule on the module via `@autodiff.register(ChildModule)` and return any state needed by backward as an explicit forward tuple output `(y, aux)`.
2. **Transparent composite `@module`s**: Express the surrounding block, layer, or multi-layer `ModuleList` step directly in HIR so cross-kernel intermediate lifetimes, loop-stacked saved activations, and cross-rank `Reshard` collectives remain visible to `analyze` and `autodiff`.

Declare a uniform sharding or execution mesh once on the `@module` class body (`mesh = Mesh(...)`); unmarked tensor annotations on that module default to `Broadcast` on `mesh`. See [placement-and-sharding.md](references/placement-and-sharding.md) for `Split`, `Partial("sum")`, sliced sub-meshes, and CuTe layout rules.

When choosing hardware primitives during HIR design (SM90 `wgmma`/TMA vs SM100 `tcgen05`/TMEM/2-CTA/block-scaled MMA), query `KernelWiki` via the [KernelWiki interface](../tilelang-optimization-loop/references/kernelwiki.md) and confirm limits against `tilefoundry target show <device_id>`.

## Co-design and iteratively swap opaque kernels

Run an iterative closed loop instead of rewriting an entire model blindly:

1. **Anchor the composite baseline**: Author the end-to-end block or training step with opaque `@module`s representing the current PyTorch or third-party baseline kernels. Verify numerical agreement first (`tilefoundry check` or `evaluator.evaluate` against the reference).
2. **Audit bottlenecks across three coupled axes**:
   - **Fusion boundaries**: Run `tilefoundry analyze model.py:Root report.txt --compute-cost --memory --roofline --performance`. Fuse memory-bound chains that eliminate HBM round-trips (packed projections `[Q, K, V, Gate]`, norm/RoPE/quantize pre-ops, activation/unpermute epilogues). Cut kernels where cross-rank `Reshard` collectives intervene (e.g., `ep > 1` cutting MoE around `all_to_all` vs fused `ep == 1`), where global layout barriers are required, or where SMEM/register footprints cliff occupancy.
   - **Forward-backward saved state**: Run `tilefoundry autodiff model.py:Step --wrt ... --saved` (or `saved_values(forward)` from `tilefoundry.passes.transforms.differentiate`). Replace bulky intermediates (`T x T` scores, gathered full-context tensors, `fp32` router temporaries) with compact `(y, aux)` tuple outputs (`lse`, chunk boundary state `h0`, `i64` top-k indices, quantized/`bf16` activations). `differentiate` performs **per-field tuple saving**, dropping unread tuple elements automatically. Compare `--recompute` selectors (`Module[:var]`, `Root.slot[.i][:var]`, `Root.slot[.i]:None`) to trade HBM residency against cheap recomputation or collective regather. Remember that a `@autodiff.register(Module)` boundary is atomic to `differentiate` (selectors targeting inside it are refused).
   - **Communication-computation overlap**: Never hide cross-rank collectives inside an opaque compute `Op`. Keep `Reshard` edges explicit in transparent composite `@module`s (`Split -> Broadcast` `all_gather` in forward; local backward rules emitting `Partial("sum")` cotangents so outer `Reshard`s lower to `reduce_scatter`; explicit `all_to_all` around routed experts). Keep independent compute branches (such as `SharedExpert` or local projections) off the collective's dependency chain so multi-stream execution overlaps communication and computation.
3. **Lower via agent glue (TileLang or pinned CuTe C++)**:
   - **Default to [TileLang](../tilelang/writing-tilelang-kernels/SKILL.md)** for rapid tiled kernel implementation, autotuning, and built-in [IKET warp-timeline profiling](../tilelang/profiling-tilelang-programs/references/iket-profiling.md).
   - **Use [pinned CuTe / CUTLASS C++](../cuda_skill/references/cute-cutlass-cpp.md)** (`external/TileFoundry/third_party/cutlass/include`) — directly or seeded from TileLang's `kernel.get_kernel_source()` — when the boundary demands custom CuTe layout algebra, warp-specialized `mbarrier`/`tcgen05`/TMEM/CLC/PDL state machines, ragged TMA descriptors, or inline PTX. Use the [`%globaltimer` Perfetto trace recipe](../cuda_skill/references/profiling-and-globaltimer.md) and `ncu -lineinfo` for in-kernel profiling.
4. **Verify, re-calibrate, and advance**: Gate every swapped kernel with a `@runtime.module` twin (`tilefoundry check`) and paired `evaluator.evaluate` vs `torch.autograd.grad` check (see [tilelang-twin.md](references/tilelang-twin.md)). Feed measured GPU latency and updated saved-state bytes back into the composite model and select the next opaque boundary to swap.

## Derive and assign subagent tasks from HIR analysis

A composite HIR graph naturally partitions multi-kernel optimization into parallel, non-overlapping subagent work packets (full template in [codesign-and-subagent-tasks.md](references/codesign-and-subagent-tasks.md)):

- **Partition along `@module` and `Reshard` cuts**: Assign each subagent a disjoint `@module` boundary (single fused forward kernel, paired forward+backward `@module` with compact `(y, aux)`, or dual-stream comm-comp overlap wrapper) and disjoint files/worktrees. Keep `tilefoundry` system-model edits and cross-lane integration with the coordinator.
- **Hand out contracts and physical ceilings, never speculative schedules**: Give each subagent:
  1. Exact boundary signature (shapes, dtypes, strides/layouts, `Split` / `Broadcast` / `Partial("sum")` ownership);
  2. Saved-state tuple contract and byte budget `(y, aux)` for differentiable modules;
  3. Standalone executable reference oracle and pass predicates (`tilefoundry check` tolerances + `torch.autograd.grad` check);
  4. Target GPU SKU/SM facts and specialist skills (`KernelWiki`, [tilelang-optimization-loop](../tilelang-optimization-loop/SKILL.md), [testing-fwd-bwd-kernels](../tilelang/testing-fwd-bwd-kernels/SKILL.md), [cuda](../cuda_skill/SKILL.md)).
  Do **not** prescribe unverified tile sizes, stage counts, or warp counts from static estimates — require the subagent to establish its schedule through lowering inspection and GPU profiling.
- **Re-integrate through objective gates**: Require each subagent to return passing correctness logs, uninstrumented latency benchmarks, and lowering/profile evidence (compatible with [worker-handoff.md](../tilelang-optimization-loop/references/worker-handoff.md) and [stage-handoff.md](../tilelang-optimization-loop/references/stage-handoff.md)) before swapping its twin and measured cost into the composite HIR model.

## Trust boundaries of static numbers

- `ideal-ns` and `bound-by` come from authored work/traffic and target specification rates; `predicted-ns` adds modeled wave sizing and per-call in-flight byte caps. Neither measures register spills, actual SM occupancy, or achieved multi-stream/pipeline overlap. Use them to rank structural cuts and spot impossible designs, then decide promotions strictly on GPU correctness and benchmark gates.

## References

- [codesign-and-subagent-tasks.md](references/codesign-and-subagent-tasks.md): Opaque `@module` + `@autodiff.register(Module)` idioms, explicit `Reshard` comm-comp overlap patterns, saved-state/`--recompute` playbook, iterative kernel-swap protocol, and subagent packet template.
- [placement-and-sharding.md](references/placement-and-sharding.md): Normative `terms` vocabulary, CuTe `Layout` translation to TileLang and CuTe C++, class-level `Mesh` / `ShardLayout` (`Split`, `Broadcast`, `Partial("sum")`), sliced sub-meshes, and target inspection.
- [tilelang-twin.md](references/tilelang-twin.md): `@runtime.module` / `@runtime.func` twins for TileLang and CuTe C++ kernels, tuple-output `tilefoundry check` commands, and paired `differentiate` + `torch.autograd.grad` verification.
