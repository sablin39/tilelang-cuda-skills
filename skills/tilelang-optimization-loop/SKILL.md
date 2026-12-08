---
name: tilelang-optimization-loop
description: Run an evidence-driven GPU kernel implementation and optimization loop from a PyTorch reference or existing kernel through baseline inspection, planning, TileLang or pinned CuTe C++ candidate edits, lowering checks, validation, benchmarking, and promotion.
---

# TileLang & CuTe Kernel Optimization Loop

Execute a repeatable experiment loop in the **task workspace**, keeping generated kernels, logs, and measurements separate from this skill suite. This workflow adapts the [KDA experiment cycle](https://github.com/mit-han-lab/kernel-design-agents) across the full chain: **system/HIR boundary → TileLang or pinned CuTe C++ source → compiler lowering/SASS → GPU validation & profiling**.

## Route by the active decision question

Read only the specialist needed for the current decision and apply its finding to the next step. Use [stage-handoff.md](references/stage-handoff.md) when handing off across iterations or subagents.

| Active question | Specialist to load |
| --- | --- |
| How should fusion boundaries, fwd-bwd saved state, comm-comp overlap, or subagent tasks be cut across a composite block/step? | [designing-with-tilefoundry](../designing-with-tilefoundry/SKILL.md) |
| What does the PyTorch / `torch.compile` baseline execute and allocate? | [torch-profiling-tilelang-programs](../tilelang/torch-profiling-tilelang-programs/SKILL.md) |
| Which Hopper/Blackwell hardware mechanism or upstream reference kernel informs this design? | [KernelWiki interface](references/kernelwiki.md) → installed `KernelWiki` |
| How should this kernel be authored in TileLang (`v0.1.16` lazy factory or eager JIT)? | [writing-tilelang-kernels](../tilelang/writing-tilelang-kernels/SKILL.md) |
| Why did compilation fail, output diverge, or an expected lowering disappear? | [debugging-tilelang-programs](../tilelang/debugging-tilelang-programs/SKILL.md) |
| Are `autograd.Function` mechanics, saved tensors, and gradients numerically valid? | [testing-fwd-bwd-kernels](../tilelang/testing-fwd-bwd-kernels/SKILL.md) |
| How should latency (`do_bench`) or warp-level IKET timelines be measured? | [profiling-tilelang-programs](../tilelang/profiling-tilelang-programs/SKILL.md) |
| Which TileLang schedule/layout/pipeline/autotuning lever tests the bottleneck? | [optimizing-tilelang-programs](../tilelang/optimizing-tilelang-programs/SKILL.md) |
| Does the kernel need pinned CuTe / CUTLASS C++, `%globaltimer` Perfetto tracing, `compute-sanitizer`, or Nsight (`ncu`/`nsys`)? | [cuda](../cuda_skill/SKILL.md) |
| How should the validated design be presented to human reviewers? | [writing-tilelang-design-docs](../tilelang/writing-tilelang-design-docs/SKILL.md) |

## 1. Establish the contract and baseline

Record the operation contract in the task ledger or `docs/draft.md`:

- **Signature & invariants**: shapes (main + non-divisible tails; for packed varlen `cu_seqlens` workloads, realistic per-rank packed token budgets `T >= 65,536` on SM90 and `T >= 163,840` on 275 GiB Blackwell, plus odd offsets, zero-length `[..., T_active, T_active]` slots, and `T_active < T_capacity` tail padding), dtypes, strides, aliasing/in-place mutation, accumulator zeroing, stream semantics, and tolerances.
- **Environment & objective**: Python interpreter, TileLang version, GPU SKU/SM capability, exact correctness and benchmark commands, workload objective, regression limits, and candidate/time budget.
- **Paired forward + backward**: When differentiating, treat forward, backward, and their saved-state tuple `(y, aux)` as **one atomic candidate** using [joint-fwd-bwd.md](references/joint-fwd-bwd.md).
- **PyTorch baseline**: Measure both eager and warmed `torch.compile` paths outside compilation time and inspect generated Inductor graphs/code via [torch-compile-inspection.md](../tilelang/torch-profiling-tilelang-programs/references/torch-compile-inspection.md).
- **Composite / multi-kernel scope**: When decisions span cross-op fusion, forward-backward saved-state bytes, `Reshard` collective overlap, or parallel subagent decomposition, model the composite block in [designing-with-tilefoundry](../designing-with-tilefoundry/SKILL.md) first and iteratively swap its opaque `@module` boundaries. Skip TileFoundry when tuning a single kernel with an already-fixed contract.

## 2. Write a compact draft and executable plan

1. **`docs/draft.md`**: Summarize baseline timings, compiled-baseline/profiler evidence, key bottlenecks, and 2–3 ranked candidate mechanisms.
2. **`docs/plan.md`**: Specify the immediate next experiment: files to edit, concrete hypothesis, expected TIR/CUDA/SASS change, validation + benchmark commands, and promotion criterion.

For large tile/stage configuration spaces, prune provably illegal shapes before spending GPU trials ([constraint-pruning.md](references/constraint-pruning.md)) and use device-matched probes ([cost-model.md](references/cost-model.md), [microbenchmark-calibration.md](../tilelang/profiling-tilelang-programs/references/microbenchmark-calibration.md)) only when amortized over broad search.

## 3. Implement and verify lowering (TileLang → CuTe C++ escalation)

Give every candidate a unique ID and parent (`c01`, `c02`, ...) and preserve its source/config:

- **Default to TileLang**: Draft and schedule with [writing-tilelang-kernels](../tilelang/writing-tilelang-kernels/SKILL.md) and [optimizing-tilelang-programs](../tilelang/optimizing-tilelang-programs/SKILL.md). Inspect specialized `tvm.tirx` IR and generated CUDA source (`get_tir`, `get_kernel_source`, `compile_flags=["--ptxas-options=--verbose"]`) via [compiler-tools.md](../tilelang/debugging-tilelang-programs/references/compiler-tools.md) to confirm that async copies (`cp.async` / TMA), swizzles, MMA atoms (`wgmma` / `tcgen05`), and register budgets actually materialized.
- **Escalate to pinned CuTe / CUTLASS C++ when justified**: When lowering inspection or warp-timeline profiling proves TileLang's frontend cannot express a required mechanism (bespoke warp-specialized `mbarrier`/`tcgen05`/TMEM/CLC/PDL state machines, ragged MoE TMA descriptors, custom PTX/atomics), lower the boundary directly against `external/TileFoundry/third_party/cutlass/include` using [cute-cutlass-cpp.md](../cuda_skill/references/cute-cutlass-cpp.md), optionally seeding from `kernel.get_kernel_source()` and `KernelWiki`.

## 4. Validate, then measure

1. **Correctness gate (mandatory before timing)**: Run the fixed numerical validation command across main shapes, ragged tails, non-contiguous strides, and repeated calls (for packed varlen kernels, include odd/empty-doc `cu_seqlens`, `T_active < T_capacity` padding, and per-step `cu_seqlens` refresh under `torch._dynamo.config.error_on_recompile = True`; plus `@runtime.module` `tilefoundry check --json` when a TileFoundry model exists). Triage failures with [debugging-tilelang-programs](../tilelang/debugging-tilelang-programs/SKILL.md), [testing-fwd-bwd-kernels](../tilelang/testing-fwd-bwd-kernels/SKILL.md), or `compute-sanitizer` ([debugging-tools.md](../cuda_skill/references/debugging-tools.md)).
2. **Controlled benchmark**: Measure passing candidates under identical warmup, L2 flush policy, timing backend (`do_bench`), and stream/allocation scope ([profiling-tilelang-programs](../tilelang/profiling-tilelang-programs/SKILL.md)); in `pytest`-gated harnesses, invoke `do_bench` and programmatic HIR checks directly under `pytest -s`. Serialize runs on shared GPUs.
3. **Diagnostic profiling**: When timing contradicts the hypothesis, inspect internal warp phases with [IKET](../tilelang/profiling-tilelang-programs/references/iket-profiling.md) (TileLang) or [`%globaltimer` Perfetto traces & `ncu`](../cuda_skill/references/profiling-and-globaltimer.md) (CuTe C++ / CUDA), then re-benchmark uninstrumented binaries for promotion.

## 5. Record the decision and iterate

Log every trial in `candidates.jsonl` (example schema in [experiment-record.md](references/experiment-record.md)) and `benchmark.csv`:

- **Identity & Hypothesis**: candidate ID, parent, source hash, config, expected lowering/runtime mechanism, and `KernelWiki` locator if used.
- **Lowering & Correctness**: observed codegen/register/spill facts and validation status/log.
- **Measurement & Decision**: per-case latencies, variation, comparison against both baseline and current best, and explicit `promote` / `reject` / `inconclusive` / `blocked` verdict with the next experiment question.

Promote only when all required correctness cases pass and the aggregate workload objective improves beyond measurement noise without violating regression or memory ceilings.

## 6. Reproduce and hand off

Re-run the final promoted source/config from scratch with the exact validation and benchmark commands, verify file hashes ([stage-handoff.md](references/stage-handoff.md)), and report:
- Promoted source/config and speedup over baseline (plus forward/backward breakdown and saved-state bytes for training ops).
- Supported shape/dtype/stride domain, rejected hypotheses, and remaining hardware headroom (when presenting a reviewer-facing technical writeup or lifetime/pipeline diagrams, format them with [writing-tilelang-design-docs](../tilelang/writing-tilelang-design-docs/SKILL.md)).
- Any reusable tool/API gap worth folding back into the suite ([improving-the-suite.md](references/improving-the-suite.md)).

For delegating bounded stages to lighter workers, use [worker-handoff.md](references/worker-handoff.md); for multi-kernel system decomposition across parallel subagents, use [codesign-and-subagent-tasks.md](../designing-with-tilefoundry/references/codesign-and-subagent-tasks.md).
