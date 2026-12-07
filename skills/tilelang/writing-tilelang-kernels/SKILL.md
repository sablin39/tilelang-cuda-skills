---
name: writing-tilelang-kernels
description: Draft TileLang operators using JIT, tensor contracts, tiled computation, and reusable kernel patterns. Use for new kernels, ports, dynamic shapes, and choosing between eager and PrimFunc-factory programming styles.
---

# Writing TileLang Kernels

Lock down the operator contract before coding: math definition, tensor shapes,
dtypes, strides, device, in-place mutation, and numerical tolerances.

When starting from a PyTorch baseline, inspect its lowering and timeline first
with [torch-compile-inspection.md](../torch-profiling-tilelang-programs/references/torch-compile-inspection.md)
and reuse that reference for validation. Reach for
[designing-with-tilefoundry](../../designing-with-tilefoundry/SKILL.md) beforehand
only when fusion boundaries, memory placement, or rounding semantics need static
modeling across competing decompositions.

## Choose the programming model

| Style | Define & outputs | Inspect / compile | Launch |
| --- | --- | --- | --- |
| PrimFunc factory (lazy) | Outer function takes hashable specialization args and returns `@T.prim_func`; `@tilelang.jit(out_idx=[-1])` allocates returned outputs (omit `out_idx` for caller-allocated outputs or when returning `T.empty` inside `@T.prim_func`) | `factory.get_tir(N, block=128)` / `kernel = factory(N, block=128)` | `out = kernel(a, b)` |
| Eager `@tilelang.jit` | `@tilelang.jit` function binds dims with `T.const("M, N")` or `T.dynamic("M")`, annotates `A: T.Tensor((M, N), dtype)`, allocates outputs with `T.empty`, and returns them (never pass `out_idx`) | `fn.get_tir(a, b)` or `fn.get_tir(M=128, N=256)` / `kernel = fn.compile(a, b)` | `out = fn(a, b)` |

Keep the existing style when extending a working codebase. See
[language-docs.md](references/language-docs.md) for runnable examples of both
modes, `T.const` vs `T.dynamic` binding rules, function-level pass/compiler
annotations, and headless `compile_only` workflows.

## Core authoring contracts

- **File-backed Python source required:** `@tilelang.jit` parses the kernel's
  AST via `inspect.getsourcelines(func)` and therefore must reside in a real
  `.py` file on disk. Defining `@tilelang.jit` functions inside `python -c`,
  `<stdin>`, or `exec()` raises `OSError: could not get source code`.
- **Loop reductions default to `clear=True`:** `T.reduce_sum`, `T.reduce_max`,
  and `T.reduce_min` overwrite their destination buffer unless `clear=False` is
  passed. Initialize accumulators once before the loop (`T.clear(sum_acc)` or
  `T.fill(max_acc, -T.infinity(accum_dtype))`), then call
  `T.reduce_*(tile, acc, dim=..., clear=False)` on every iteration.
- **Mask reduction tails with the algebraic identity:** hardware safe-memory
  guards pad out-of-bounds loads with `0`, which corrupts `reduce_max`,
  `reduce_min`, and `exp` in partial tiles. Apply explicit masks such as
  `T.if_then_else(col < N, val, -T.infinity(dtype))` before `reduce_max` and
  `0` before `reduce_sum`.
- **Hashable compile-time arguments:** every non-tensor JIT argument and its
  default value must be hashable and immutable (`int`, `str`, `bool`, `tuple`).
  Passing a `list` or `dict` raises `TypeError` on cache-key construction.
- **Pin CUDA architecture when headless or cross-compiling:** bare
  `target="cuda"` (or `"auto"`) probes a live GPU and raises `ValueError` when
  no device is visible. Pass an explicit target dict such as
  `target={"kind": "cuda", "arch": "sm_90a"}` or set
  `TILELANG_DEFAULT_TARGET='{"kind": "cuda", "arch": "sm_90a"}'`.
- **Direct `T.Parallel` vs staged shared memory:** write pure elementwise ops
  directly over global tensors in `T.Parallel` with bounds guards. Stage through
  `T.alloc_shared` only when threads cooperate, transpose layouts, or feed
  `T.gemm` / tile reductions.
- **Synchronous `T.copy` vs explicit async:** `T.copy` has synchronous semantics
  even when lowered to `cp.async` or TMA. Use inferred
  `T.Pipelined(..., num_stages=N)` first; explicit `T.async_copy`,
  `T.wgmma_gemm`, or `T.tcgen05_gemm` require manual completion waits (see
  [pipeline-and-layouts.md](../optimizing-tilelang-programs/references/pipeline-and-layouts.md)).

## Templates, references, and lowering inspection

Start from the closest runnable pattern in
[kernel-templates.md](references/kernel-templates.md) and check DSL signatures
in [api-quick-reference.md](references/api-quick-reference.md):

| Operator class | Starting pattern / upstream checkout reference | Critical contract |
| --- | --- | --- |
| Elementwise (1D / 2D) | Templates 1–2 (`T.Parallel`), `docs/deeplearning_operators/elementwise.md` | Direct global `T.Parallel` with bounds guard; no shared-memory staging |
| Row / tile reduction | Template 3, `examples/norm/`, `examples/online_softmax/` | `clear=False` inside tile loops; `-T.infinity(dtype)` / `0` tail masks |
| Dense & fused GEMM | Templates 4–5 & 7, `docs/deeplearning_operators/{matmul,gemv}.md`, `examples/gemm/` | `(a.float() @ b.float()).to(c.dtype)` reference; operand transpose flags |
| Dynamic-shape kernels | Template 6 (`T.dynamic`), [language-docs.md](references/language-docs.md) | Explicit `input_tensors=[...]` in `Profiler`; separate stride contract |
| Flash / linear attention | `examples/flash_attention/`, `examples/linear_attention/` | Online `lse` base convention, causal mask alignment, atomic backward zeroing |
| Warp-specialized SM90/SM100 | `examples/aws/`, [KernelWiki](../../tilelang-optimization-loop/references/kernelwiki.md) | `PersistentTileScheduler` / `WSSchedule`, `mbar` completion on `tcgen05` |

Browse upstream [examples](https://github.com/tile-ai/tilelang/tree/main/examples)
and [operator guides](https://github.com/tile-ai/tilelang/tree/main/docs/deeplearning_operators)
when adapting larger kernels. Inspect generated code before adding schedule
complexity:

- `fn.get_tir(...)`: specialized `tvm.tirx.PrimFunc` prior to lowering.
- `kernel.get_kernel_source()` / `kernel.get_host_source()`: emitted CUDA and host launch checks.
- `tilelang.tools.compile_only`: headless CUDA/C source emission without a GPU.

## Specialist routing

Route failures and pass traces to [debugging-tilelang-programs](../debugging-tilelang-programs/SKILL.md) ([compiler-tools.md](../debugging-tilelang-programs/references/compiler-tools.md)), latency baselines to [profiling-tilelang-programs](../profiling-tilelang-programs/SKILL.md), bottleneck-driven tuning to [optimizing-tilelang-programs](../optimizing-tilelang-programs/SKILL.md), autograd wrappers to [testing-fwd-bwd-kernels](../testing-fwd-bwd-kernels/SKILL.md), and reviewer-facing explanations to [writing-tilelang-design-docs](../writing-tilelang-design-docs/SKILL.md).

## Completion

Report the kernel and reference file paths, exact validation command, supported
shape/dtype/stride contract, and tested cases (including non-divisible tails,
supported strides, and extreme finite inputs for exponentials/normalizations).

When participating in [tilelang-optimization-loop](../../tilelang-optimization-loop/SKILL.md), return a bounded stage report following [stage-handoff.md](../../tilelang-optimization-loop/references/stage-handoff.md).
