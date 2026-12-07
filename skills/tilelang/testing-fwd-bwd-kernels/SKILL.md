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

Route compile or memory errors to
[debugging-tilelang-programs](../debugging-tilelang-programs/SKILL.md) and
end-to-end backward timing (including buffer zeroing and output casts) to
[profiling-tilelang-programs](../profiling-tilelang-programs/SKILL.md).

## Completion

Report wrapper and kernel file paths, supported forward/backward shape, dtype,
and stride contract, exact test command, checked shapes/layouts/repeated-call
cases, max errors per output and gradient, and higher-order derivative status.

When participating in [tilelang-optimization-loop](../../tilelang-optimization-loop/SKILL.md), return a bounded stage report following [stage-handoff.md](../../tilelang-optimization-loop/references/stage-handoff.md).
