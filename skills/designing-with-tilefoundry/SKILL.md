---
name: designing-with-tilefoundry
description: Author TileFoundry HIR, model baseline systems with opaque kernel modules, co-design fusion boundaries, forward-backward saved state, and communication-computation overlap, derive bounded subagent tasks for iterative kernel replacement, and verify TileLang or CuTe C++ runtime twins against the evaluator.
---

# Designing with TileFoundry

Use TileFoundry as the **system and semantic co-design plane** above executable GPU kernels:

- **Composite block, layer, or distributed training/inference step**: Represent existing PyTorch, `torch.compile`, or third-party kernels as **opaque `@module` boundaries** inside a transparent composite HIR graph. Audit static traffic, saved-state bytes, and explicit `Reshard` collectives to co-design fusion cuts, forward-backward state, and comm-comp overlap, then **iteratively swap** opaque modules into optimized **TileLang** or **CuTe / CUTLASS C++** kernels.
- **Single fused operator**: Express exact mathematical semantics, memory placement, and CuTe layouts in HIR, check roofline/capacity trade-offs with `tilefoundry analyze`, and gate your executable kernel via a `@runtime.module` twin (`tilefoundry check`).

Do **not** use TileFoundry's internal `schedule` / `finalize` TIR lowering to emit production CUDA binaries. Treat the agent as the executable lowering glue: implement kernel boundaries in [TileLang](../writing-tilelang-kernels/SKILL.md) (fast default) or [CuTe / CUTLASS C++](../cuda/SKILL.md) (resolving stable CUTLASS headers on demand via [cute-cutlass-cpp.md](../cuda/references/cute-cutlass-cpp.md)), and use TileFoundry to model, decompose, and numerically verify every swap.

For tuning an isolated kernel whose boundary and saved-state contract are already settled, go directly to [tilelang-optimization-loop](../tilelang-optimization-loop/SKILL.md) or [cuda](../cuda/SKILL.md).

## Environment and CLI probes

TileFoundry (`tilefoundry[all]==0.0.4`) and TileLang (`tilelang==0.1.16`) install from PyPI when installing `tilelang-cuda-skills` (or directly via `pip install "tilefoundry[nvidia]==0.0.4"`). Activate the environment's `bin/` on `PATH` and query the installed CLI directly:

```bash
tilefoundry --help
tilefoundry target list
tilefoundry spec
tilefoundry tutorial
tilefoundry tutorial optimize
tilefoundry tutorial training
tilefoundry analyze --help
tilefoundry autodiff --help
tilefoundry check --help
```

Primary installed specifications (`tilefoundry spec <topic>`):

- `hir` / `parser`: `@module`, `@func`, `Tensor[...]` lexical placement annotations, `ConstTensor`, `ModuleList`.
- `terms` and `shard`: normative `unit`, `topology`, `mesh`, `placement`, CuTe `Layout(shape, stride)`, `Split`, `Broadcast`, `Varying`, `Partial("sum")`, and `Reshard`.
- `passes`: `differentiate`, `saved_values`, `@autodiff.register(Module)`, per-field tuple saving, `--recompute` selectors, and `ModuleList` cut rules.
- `analysis`: `compute-cost`, `memory`, `roofline`, and `performance` contracts.
- `evaluator` and `runtime`: reference evaluation, `ShardTensor` slicing, `@runtime.module` twins, and `tilefoundry check` predicates.

In `pytest`-gated harnesses where direct CLI subcommands are restricted, invoke the equivalent Python APIs (`analysis.check_program`, `analysis.analyze`, `differentiate.differentiate`, `differentiate.saved_values`, `evaluator.evaluate`) directly inside `pytest -s` tests.

## Author HIR: transparent composites around opaque kernels

Keep two `@module` roles distinct (see [codesign-and-subagent-tasks.md](references/codesign-and-subagent-tasks.md) for complete idioms):

1. **Opaque kernel `@module`s**: Wrap an atomic kernel launch (a PyTorch baseline op, a vendor kernel such as FlashAttention/cuBLAS, or a candidate TileLang/CuTe C++ kernel) around registered leaf `Op`(s) (`typeinfer`, `access.register_relation`, `cost.register`, `evaluator.register`). For training, attach a reverse-mode rule on the module via `@autodiff.register(ChildModule)` and return any state needed by backward as an explicit forward tuple output `(y, aux)`. Putting the rule on the `Module` (rather than only on the inner `Op`) prevents an enclosing `--recompute` selector from entering the module and re-running the forward kernel during backward just to regenerate `aux`.
2. **Transparent composite `@module`s**: Express the surrounding block, layer, or multi-layer `ModuleList` step directly in HIR so cross-kernel intermediate lifetimes, loop-stacked saved activations, and cross-rank `Reshard` collectives remain visible to `analyze` and `autodiff`. `differentiate` builds `<Name>Forward` and `<Name>Backward` with no implicit loss or step; compose an authored `Step` `@module` calling `out, saved = forward(...)` and `backward(dy, saved)` to analyze combined `fwd + bwd` FLOPs, traffic, and peak memory.

Declare the execution mesh on the `@module` class body (`mesh = MESH`) and write sharded `@func` annotations and `tf.reshard` layouts with **lexical placement sugar** (`Tensor[(TOKENS @ mesh.cp, WIDTH), "bf16", "gmem"]`, unmarked `Broadcast` `(TOKENS, WIDTH)`, `(H, F) @ {mesh.tp @ P("sum")}`, `(Layout(...) | Swizzle(...)) @ {cta.row @ V()}`, `layout @ mesh[s]`). Reserve programmatic `ShardLayout.from_logical(...)` + `TensorType(...)` for Python-level custom-`Op` `@typeinfer.register` rules and multi-config factories (see [placement-and-sharding.md](references/placement-and-sharding.md)).

When choosing hardware primitives during HIR design (SM90 `wgmma`/TMA vs SM100 `tcgen05`/TMEM/2-CTA/block-scaled MMA), query `KernelWiki` via the [KernelWiki interface](../tilelang-optimization-loop/references/kernelwiki.md) and confirm limits against `tilefoundry target show <device_id>`.

## Co-design and iteratively swap opaque kernels

Run an iterative closed loop instead of rewriting an entire model blindly:

1. **Anchor the composite baseline**: Author the end-to-end block or training step with opaque `@module`s representing the current PyTorch or third-party baseline kernels. Verify numerical agreement first (`tilefoundry check` or `evaluator.evaluate` against the reference).
2. **Audit bottlenecks across three coupled axes**:
   - **Fusion boundaries**: Run `tilefoundry analyze model.py:Root report.txt --compute-cost --memory --roofline --performance`. Fuse memory-bound chains that eliminate HBM round-trips (packed projections `[Q, K, V, Gate]`, norm/RoPE/quantize pre-ops, activation/unpermute epilogues). Cut kernels where cross-rank `Reshard` collectives intervene (`ep > 1` cutting MoE around `all_to_all` vs fused `ep == 1`), where global layout barriers are required, or where SMEM/register footprints cliff occupancy.
   - **Forward-backward saved state**: Run `tilefoundry autodiff --wrt ... --saved model.py:Mod` (which prints per-GPU local shard bytes and two summary totals: `held` for newly retained forward activations vs `parameters` for caller-held inputs) or call `saved_values(forward)`. Replace bulky intermediates (`T x T` scores, gathered full-context tensors, `fp32` router temporaries) with compact `(y, aux)` tuple outputs (`lse`, chunk boundary state `h0`, `i64` top-k indices, quantized/`bf16` activations); `differentiate` performs **per-field tuple saving**, dropping unread tuple elements automatically. Compare `--recompute` selectors (`Module[:var]`, `Root.slot[.i][:var]`, `Root.slot[.i]:None`) to trade `held` bytes against cheap recomputation or collective regather. Note that a `@autodiff.register(Module)` boundary refuses interior selectors, and per-slot `--recompute Root.layers.i` cuts the `ModuleList` loop and refuses subtrees that take `ConstTensor` parameters.
   - **Communication-computation overlap**: Never hide cross-rank collectives inside an opaque compute `Op`. Keep `Reshard` edges explicit in transparent composite `@module`s (`Split -> Broadcast` `all_gather` in forward automatically differentiates into `Partial("sum") -> Split` `reduce_scatter` in backward; explicit `all_to_all` around routed experts). Keep independent compute branches (such as `SharedExpert` or local projections) off the collective's dependency chain so multi-stream execution overlaps communication and computation.
3. **Lower via agent glue (TileLang or CuTe C++)**:
   - **Default to [TileLang](../writing-tilelang-kernels/SKILL.md)** for rapid tiled kernel implementation, autotuning, and built-in [IKET warp-timeline profiling](../profiling-tilelang-programs/references/iket-profiling.md).
   - **Use [CuTe / CUTLASS C++](../cuda/references/cute-cutlass-cpp.md)** (directly or seeded from TileLang's `kernel.get_kernel_source()`, fetching stable `NVIDIA/cutlass` headers on demand via `ensure_cutlass_includes()`) when the boundary demands custom CuTe layout algebra, warp-specialized `mbarrier`/`tcgen05`/TMEM/CLC/PDL state machines, ragged TMA descriptors, or inline PTX. Use the [`%globaltimer` Perfetto trace recipe](../cuda/references/profiling-and-globaltimer.md) and `ncu -lineinfo` for in-kernel profiling.
4. **Verify, re-calibrate, and advance**: `differentiate` takes custom `@autodiff.register` rules as given without verifying gradient math; gate every swapped kernel with `@evaluator.register` + `torch.autograd.grad` parity and a `@runtime.module` twin (`tilefoundry check --json`, see [tilelang-twin.md](references/tilelang-twin.md)). Feed measured GPU latency and updated saved-state bytes back into the composite model and select the next opaque boundary to swap.

## Derive and assign subagent tasks from HIR analysis

A composite HIR graph naturally partitions multi-kernel optimization into parallel, non-overlapping subagent work packets (full template in [codesign-and-subagent-tasks.md](references/codesign-and-subagent-tasks.md)):

- **Partition along `@module` and `Reshard` cuts**: Assign each subagent a disjoint `@module` boundary (single fused forward kernel, paired forward+backward `@module` with compact `(y, aux)`, or dual-stream comm-comp overlap wrapper) and disjoint files/worktrees. Keep `tilefoundry` system-model edits and cross-lane integration with the coordinator.
- **Hand out contracts and physical ceilings, never speculative schedules**: Give each subagent:
  1. Exact boundary signature (shapes, dtypes, strides/layouts, `Split` / `Broadcast` / `Partial("sum")` ownership);
  2. Saved-state tuple contract and byte budget `(y, aux)` for differentiable modules;
  3. Standalone executable reference oracle and pass predicates (`tilefoundry check` tolerances + `torch.autograd.grad` check);
  4. Target GPU SKU/SM facts and specialist skills (`KernelWiki`, [tilelang-optimization-loop](../tilelang-optimization-loop/SKILL.md), [testing-fwd-bwd-kernels](../testing-fwd-bwd-kernels/SKILL.md), [cuda](../cuda/SKILL.md)).
  Do **not** prescribe unverified tile sizes, stage counts, or warp counts from static estimates; require the subagent to establish its schedule through lowering inspection and GPU profiling.
- **Re-integrate through objective gates**: Require each subagent to return passing correctness logs, uninstrumented latency benchmarks, and lowering/profile evidence (compatible with [worker-handoff.md](../tilelang-optimization-loop/references/worker-handoff.md) and [stage-handoff.md](../tilelang-optimization-loop/references/stage-handoff.md)) before swapping its twin and measured cost into the composite HIR model.

## Trust boundaries of static numbers

- **Exact inter-kernel accounting vs intra-kernel approximations**: HIR `analyze` and `autodiff --saved` account inter-kernel `gmem` byte deltas, saved-activation `held` bytes, per-copy `Varying` nested-swizzle `tf.bitcast` footprints, and uniform `Reshard` collective volumes accurately. `ideal-ns` and `bound-by` come from authored work/traffic and target specification rates; `predicted-ns` adds modeled wave sizing and per-call in-flight byte caps, ignoring register spills and real SM occupancy.
- **Known static HIR boundaries on Blackwell, MXFP8, and dynamic MoE**:
  1. Multi-stage TMA (`CopyAsyncTensor`) charges `N x` SMEM capacity synchronously (`ON_RETURN`) without modeling cross-iteration software-pipelined latency hiding in `--performance`;
  2. SM100 `tcgen05` (`smem -> tmem`) pathways and CTA-cluster TMA multicast are not modeled in HIR, so cluster-multicast GEMMs overcount `@total` `gmem` reads by `2x` to `4x`;
  3. Built-in `tf.cast(..., "f8e8m0")` and `tf.quant` do not implement OCP MXFP8 `RCEIL` power-of-two scale rounding (model MXFP8 `RCEIL` + `SWIZZLE_32_4_4` explicitly or via custom `Op`s);
  4. `ShardLayout` models uniform axis partitioning across `Mesh` ranks and cannot price data-dependent MoE `all_to_allv` token skew or dynamic expert load imbalance.
  Use static HIR to rank inter-kernel dataflow cuts and saved-state trade-offs, then decide promotions strictly on GPU correctness and benchmark gates.

## References

- [codesign-and-subagent-tasks.md](references/codesign-and-subagent-tasks.md): Opaque `@module` + `@autodiff.register(Module)` idioms, explicit `Step` and `Reshard` comm-comp overlap patterns, saved-state/`--recompute` playbook, iterative kernel-swap protocol, and subagent packet template.
- [placement-and-sharding.md](references/placement-and-sharding.md): Normative `terms` vocabulary, lexical placement sugar (`dim @ mesh.axis`, `@ {mesh.axis @ P("sum")}`, `@ {cta.row @ V()}`, `layout @ mesh[s]`), `LexicalMeshReferenceRule`, programmatic `ShardLayout.from_logical` pitfalls, CuTe `Layout` translation, and target inspection.
- [tilelang-twin.md](references/tilelang-twin.md): `@runtime.module` / `@runtime.func` twins for TileLang and CuTe C++ kernels, tuple-output and sharded `CheckStep` `tilefoundry check --json` commands, and paired `differentiate` + `torch.autograd.grad` verification.
