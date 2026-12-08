---
name: testing-fwd-bwd-kernels
description: Implement and validate forward and backward TileLang kernels integrated with torch.autograd.Function. Use for custom differentiable operators and gradient mismatches; use the writing or debugging skills for forward-only kernels.
---

# Testing Forward and Backward Kernels

Wrap forward and backward TileLang kernels cleanly in `torch.autograd.Function`
and verify every differentiable gradient against a reference. For joint
forward+backward candidate promotion and combined latency objectives, follow
[joint-fwd-bwd.md](../../tilelang-optimization-loop/references/joint-fwd-bwd.md).

## `torch.autograd.Function` and saved-state hygiene

- **Saved tensors vs scalar metadata:** save tensors strictly through
  `ctx.save_for_backward(...)` (never assign live tensors to `ctx.foo = tensor`,
  which bypasses autograd version tracking and leaks memory). Store scalar sizes,
  scale factors, and boolean flags directly on `ctx`.
- **Gradient arity, guards, and dtypes:** `backward` must return one entry per
  `forward` argument (`None` for non-tensor parameters and for any tensor input
  where `not ctx.needs_input_grad[i]`). Cast `float32`-accumulated gradients back
  to the corresponding forward input's `dtype` before returning.
- **Upstream gradient layout:** upstream `dO` may be non-contiguous, transposed,
  or stride-0 expanded (e.g. after `.sum()` or broadcasting) even when forward
  inputs were contiguous. Call `dO = dO.contiguous()` unless the backward kernel
  explicitly declares `T.StridedTensor`.
- **First-order boundary:** raw TileLang kernel launches do not record a PyTorch
  autograd graph inside `backward`. Decorate `backward` with
  `@torch.autograd.function.once_differentiable` unless higher-order derivatives
  are explicitly implemented with `Function` wrappers.

## Atomic accumulation and TileLang atomic intrinsics

- **Fresh `float32` zeroing on every backward call:** when multiple CTAs scatter
  partial gradients into a shared buffer, omit that buffer from `out_idx`
  (`out_idx=None` or return only owned tiles) and allocate/zero a `torch.float32`
  accumulation tensor **inside `backward()` before every launch**
  (`torch.zeros(shape, dtype=torch.float32, device=device)`). Reusing an unzeroed
  workspace across calls silently corrupts gradients on the second invocation.
- **TileLang CUDA atomic additions:**
  - `T.atomic_add(dst, value, memory_order=None, return_prev=False, use_tma=False)`:
    supports both scalar element updates (`T.atomic_add(dW[col], val)`) and
    tile-region accumulation (`T.atomic_add(dQ[row_start, 0], dQ_tile)`). On
    SM90+, `use_tma=True` lowers eligible tile-region updates through TMA
    `cp.reduce`.
  - `T.atomic_addx2(dst, value, return_prev=False)`: vectorized 2-element atomic
    add (`float16` pairs; `bfloat16` pairs on SM80+).
  - `T.atomic_addx4(dst, value, return_prev=False)`: vectorized 4-element
    `float4` atomic add (SM90+).

See [gradient-testing-patterns.md](references/gradient-testing-patterns.md) for a
complete dtype-preserving matmul wrapper and reusable `compare_backward` helper,
and [fwd-bwd-examples.md](references/fwd-bwd-examples.md) for a runnable
multi-output forward (`out_idx=[-2, -1]`) + preallocated `float32` atomic
backward example alongside online-softmax `lse` / `Delta` contracts.

## Gradient verification and mismatch localization

1. **Detached clones & random upstream gradients:** clone inputs with matching
   `requires_grad`, compare forward outputs first, and drive both paths with the
   exact same random upstream `torch.randn_like(out)` (never `out.sum()` alone,
   which masks permutation and row-scaling bugs).
2. **Shape, layout, and state coverage:** test nonsquare dimensions (catches
   transposed axes), non-divisible tail sizes, supported dtypes (`fp16`, `bf16`),
   partial `requires_grad` combinations (`(True, False)`), non-contiguous
   upstream `dO`, and back-to-back invocations (catches stale atomic buffers).
3. **Reference checks vs `gradcheck`:** validate `fp16`/`bf16` Tensor Core
   kernels against a `float32` PyTorch reference; reserve
   `torch.autograd.gradcheck` for small `float64`-capable kernels.
4. **Phase isolation:** for `C = A @ B`, verify `dA = dC @ B^T` and
   `dB = A^T @ dC` separately. For online-softmax / attention operators, check
   `out`, saved `lse` (natural `log` vs base-2 `log2` scale), and
   `Delta = rowsum(O * dO)` in order before debugging `dQ`/`dK`/`dV`.

## Packed varlen (`cu_seqlens`) and zero-recompilation discipline

For packed variable-length sequence kernels (varlen attention, recurrent scans,
MoE/jagged projections taking `cu_seqlens` of shape `[num_seqs + 1]` in `int32`):

- **Production packed token budgets:** validate and benchmark at realistic
  per-rank packed capacities (`T >= 65,536` tokens on SM90; `T >= 163,840` tokens
  on 275 GiB Blackwell) in addition to fast smoke shapes. Toy `4,096`-token
  batches hide L2 residency cliffs, `int32` offset arithmetic bugs, and CTA
  wave-quantization tails.
- **Adversarial `cu_seqlens` edge cases:** test odd unaligned offsets (where
  `cu_seqlens[b] * row_stride_bytes` is not 16B-aligned), `seqlen = 1` documents,
  repeated zero-length document slots (`[..., k, k, ...]` and terminal
  `[..., T_active, T_active]`), and masked tail padding (`T_active < T_capacity`,
  verifying inactive `[T_active, T_capacity)` slots neither bleed into active
  gradients nor propagate `NaN`s).
- **Zero-recompilation per-step `cu_seqlens` refresh:** run consecutive
  forward+backward steps with changing `cu_seqlens` (different document counts
  and lengths inside fixed `T_capacity`) under
  `torch._dynamo.config.error_on_recompile = True`. Keep `T_capacity` / sequence
  count symbolic (`T.symbolic` in TileLang, runtime pointer + `num_seqs` scalar
  in `tvm_ffi` / `load_inline`) and never pass `cu_seqlens.tolist()` or per-step
  Python-int `max_seqlen` as JIT specialization keys.

Route compile or memory errors to
[debugging-tilelang-programs](../debugging-tilelang-programs/SKILL.md) and
end-to-end backward timing (including buffer zeroing and output casts) to
[profiling-tilelang-programs](../profiling-tilelang-programs/SKILL.md).

## Completion

Report wrapper and kernel file paths, supported forward/backward shape, dtype,
and stride contract, exact test command, checked shapes/layouts/repeated-call
cases, max errors per output and gradient, and higher-order derivative status.

When participating in [tilelang-optimization-loop](../../tilelang-optimization-loop/SKILL.md), return a bounded stage report following [stage-handoff.md](../../tilelang-optimization-loop/references/stage-handoff.md).
