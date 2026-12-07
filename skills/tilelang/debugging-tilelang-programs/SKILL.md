---
name: debugging-tilelang-programs
description: Diagnose TileLang compilation, host argument, memory-liveness, runtime, and numerical failures. Use for failing kernels, buffer lifetime or shared-memory reuse analysis, generated-code and TVM-pass inspection, lowering traces, layout diagnostics, and minimal reproducers.
---

# Debugging TileLang Programs

Reproduce with the active Python interpreter, target architecture, fixed random seed, and `TILELANG_DISABLE_CACHE=1` whenever inspecting compiler diagnostics or pass traces.

## Symptom-to-Fix Triage

| Symptom | Exact check | Exact fix |
| --- | --- | --- |
| GEMM reduction dimension mismatch on `A @ B.T` | Inspect physical buffer shapes and `transpose_A` / `transpose_B` flags in `get_tir(...)` | For `transpose_B=True`, declare `A` `(BM, BK)`, **`B` `(BN, BK)`** (not `(BK, BN)`), and accumulator `(BM, BN)` |
| Host dtype, rank, shape, or stride assertion | Inspect launcher checks via `kernel.get_host_source()` | Pass `.contiguous()` tensors if contiguous is the contract, or declare explicit dynamic/strided tensor parameters |
| Pinned/mapped CPU tensor rejected by CUDA launcher | Check `device` of every argument and host buffer annotations | Declare `T.annotate_host_mapped_buffers(buf)` inside the kernel (`cython`/`tvm_ffi`), pass registered/mapped CPU storage, and `torch.cuda.synchronize()` before CPU reads |
| Compilation or codegen fails before a `JITKernel` exists | Dump `get_tir(...)`, run `compile_only`, or set `TL_LOWER_TRACE=terminal TILELANG_DISABLE_CACHE=1` | Locate the first failing pass in [compiler-tools.md](references/compiler-tools.md) and fix the unsupported construct, layout, or target arch |
| Device illegal memory access, TMA descriptor error, or hang | Run with `CUDA_LAUNCH_BLOCKING=1`, `TILELANG_EMIT_LINE_DIRECTIVES=2`, and `compute-sanitizer` | Fix OOB indexing, satisfy 16B/128B TMA alignment and stride rules, or pair explicit `T.async_copy` with commit/wait and thread barrier sync |
| Corruption disappears when pipeline stages or buffers change | Compile with `TL_DEBUG_MERGE_SHARED_MEMORY_ALLOCATIONS: True`, then A/B `TL_DISABLE_SHARED_MEMORY_REUSE: True` | Extend barrier/wait coverage across async DMA/WGMMA/warp-specialized consumers; see [buffer-lifetime-analysis.md](references/buffer-lifetime-analysis.md) |
| Values already wrong right after global->shared/fragment load | `T.print(A_shared, msg="load")` on a 1-tile reproducer | Fix tile base offset, stride calculation, input cast, or load predicate |
| Load matches reference, accumulator differs | `T.print(C_local, msg="acc")` after 1 `k` step | Add `T.clear(C_local)` before the loop, verify `transpose_A`/`transpose_B` and scale, and accumulate in `T.float32` |
| Accumulator matches, global output differs | Compare `C_local` vs final global tensor on 1 tile | Fix epilogue cast, output tile coordinates, split-K/atomic zeroing, or writeback predication |
| Tail tiles or `max`/softmax rows corrupted | Test non-multiple dimensions where safe-memory legalization masks OOB loads | Safe-memory pads OOB global loads with `0`; explicitly mask or fill OOB lanes with `-T.infinity(dtype)` before `max`/`exp` reductions |
| `NaN`/`Inf` on extreme finite inputs | Test large positive/negative finite inputs (`±1e4` in fp16/bf16) | Subtract row max before `T.exp`, guard `log`/division denominators, and keep reductions in `T.float32` |
| Run-to-run output drift | Run fresh-clone repeated-launch check and `compute-sanitizer --tool racecheck` | Zero in-place/atomic outputs every call, add missing barriers, and distinguish expected FP atomic reassociation from data races |

For unfamiliar PTX/TMA/WGMMA/tcgen05 hardware rules, cross-check lowering requirements via [kernelwiki.md](../../tilelang-optimization-loop/references/kernelwiki.md). Route `autograd.Function` backward mismatches to [testing-fwd-bwd-kernels](../testing-fwd-bwd-kernels/SKILL.md).

## Lazy vs. Eager `@tilelang.jit` Inspection

`@tilelang.jit` infers **lazy** mode when the function returns a `@T.prim_func` and **eager** mode when it uses the DSL builder with tensor arguments:

```python
# Lazy @tilelang.jit: calling factory(...) returns a compiled JITKernel
tir = matmul_factory.get_tir(M, N, K)          # specialized PrimFunc before device compile
kernel = matmul_factory(M, N, K)               # returns JITKernel (does not launch)
cuda_src = kernel.get_kernel_source()          # generated device code
host_src = kernel.get_host_source()            # host shape/stride/dtype/device checks

# Eager @tilelang.jit: calling fn(a, b) compiles AND launches immediately, returning tensors
tir = eager_fn.get_tir(a, b)                   # specialized PrimFunc without launching
cuda_src = eager_fn.get_kernel_source(a, b)    # generated device code
kernel = eager_fn.compile(a, b)                # required for JITKernel methods:
host_src = kernel.get_host_source()            # or kernel.get_profiler(), kernel.prim_func
```

Use [compiler-tools.md](references/compiler-tools.md) for GPU-free `compile_only`, `TL_LOWER_TRACE`, `pass_visualizer`, layout plots, and `--ptxas-options=--verbose`.

## Runtime Faults, Line Directives, and Sanitizers

Anchor every emitted CUDA line (including synthesized statements and closing braces) back to Python source lines with level `2` line directives (`PassConfigKey.TL_EMIT_LINE_DIRECTIVES: 2` or `TILELANG_EMIT_LINE_DIRECTIVES=2`), then run [compute-sanitizer](../../cuda_skill/references/debugging-tools.md) on a fresh cache miss:

```bash
CUDA_LAUNCH_BLOCKING=1 TILELANG_DISABLE_CACHE=1 TILELANG_EMIT_LINE_DIRECTIVES=2 \
  python repro.py
TILELANG_DISABLE_CACHE=1 TILELANG_EMIT_LINE_DIRECTIVES=2 \
  compute-sanitizer --error-exitcode 1 --tool memcheck python repro.py
# Use --tool racecheck (shared-memory hazards), --tool initcheck (uninitialized device reads), or --tool synccheck (divergent barriers)
```

When using `T.print(buf, msg="...")` or `T.device_assert(cond, msg)` on shared buffers or fragments, keep all participating threads in uniform control flow—placing collective `T.print` inside a thread-divergent branch can deadlock. Remove `T.print` before timing:

```python
# Inside T.Kernel(grid_x, grid_y, threads=128) as (bx, by):
if bx == 0 and by == 0:                      # block-uniform guard (safe for collective print)
    T.print(A_shared, msg="tile(0,0) load")
    T.print(C_local, msg="tile(0,0) accum")

# Safe-memory OOB padding pads out-of-bounds loads with 0; guard max/softmax reductions explicitly:
for i, j in T.Parallel(block_M, block_N):
    scores[i, j] = T.if_then_else(by * block_M + i < M and bx * block_N + j < N,
                                  A[by * block_M + i, bx * block_N + j],
                                  -T.infinity(dtype))
```

For mapped/pinned CPU buffers accessed directly from a CUDA kernel (`cython` or `tvm_ffi` backend):

```python
@T.prim_func
def write_host(src: T.Tensor((N,), T.float32), dst_cpu: T.Tensor((N,), T.float32)):
    T.annotate_host_mapped_buffers(dst_cpu)  # caller passes pinned/mapped CPU tensor & syncs after launch
    with T.Kernel(T.ceildiv(N, 128), threads=128) as bx:
        for tx in T.Parallel(128):
            if bx * 128 + tx < N:
                dst_cpu[bx * 128 + tx] = src[bx * 128 + tx]
```

## Safe Repeated-Launch Consistency Check

Do **not** rely on `profiler.assert_consistent()` arbitrarily: it iterates `zip(lib_outs, ref_outs)` without wrapping a single returned `torch.Tensor` (comparing dim-0 rows instead of outputs, or raising `TypeError` when `out_idx=None`) and reuses the same `ins` list across iterations (corrupting kernels that mutate inputs or accumulators in place). Check determinism with fresh cloned inputs and explicit synchronization:

```python
ref = run_kernel(*[x.clone() for x in base_inputs])
torch.cuda.synchronize()
for _ in range(10):
    out = run_kernel(*[x.clone() for x in base_inputs])
    torch.cuda.synchronize()
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
```

## Delta-Debugging a Stable Failure (`tilelang.autodd`)

Once a failure prints a deterministic stdout/stderr substring, shrink the script automatically:

```bash
python -m tilelang.autodd repro.py \
  --err-msg "Check failed: " -o minimized.py --backend subproc --timeout 60 -j 1
```

- Protect mandatory setup or verification from deletion with `# autodd: freeze` (next statement), `# autodd: freeze-start` ... `# autodd: end-freeze`, or `from tilelang.autodd import __freeze__` (`with __freeze__:` / `__freeze__(expr)`).
- `--jobs` (`-j`) must be a positive integer (`>= 1`); keep `-j 1` when workers share one GPU, and re-run `minimized.py` directly because `--err-msg` matches stdout/stderr text regardless of exit code.

When participating in [tilelang-optimization-loop](../../tilelang-optimization-loop/SKILL.md), record findings using [stage-handoff.md](../../tilelang-optimization-loop/references/stage-handoff.md).
