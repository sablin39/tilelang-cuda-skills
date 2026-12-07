# Autotuning and Parallel Compilation Guide

Use `@tilelang.autotune` or `AutoTuner` to search bounded configuration spaces on
a pinned GPU, and `par_compile` to precompile candidate batches across CPU
processes.

## Lazy `@tilelang.autotune` and per-config `pass_configs`

Stack `@tilelang.autotune` above `@tilelang.jit`. Configuration dicts map tunable
parameter names to values and may include the reserved `"pass_configs"` key,
which merges per-candidate `PassConfigKey` overrides over the decorator's base
`pass_configs`:

```python
import torch
import tilelang
import tilelang.language as T
from tilelang.autotuner import set_autotune_inputs

def ref_matmul(a, b):
    return (a.float() @ b.float()).to(a.dtype)

CONFIGS = [
    {"block_M": 128, "block_N": 128, "block_K": 32, "num_stages": 3},
    {"block_M": 128, "block_N": 256, "block_K": 64, "num_stages": 3,
     "pass_configs": {tilelang.PassConfigKey.TL_LAYOUT_COST_MODEL: "io-aware"}},
]

@tilelang.autotune(configs=CONFIGS, ref_prog=ref_matmul, warmup=5, rep=20, rtol=1e-2, atol=1e-2)
@tilelang.jit(out_idx=[-1])
def matmul_lazy(M: int, N: int, K: int, block_M: int = 128, block_N: int = 128,
                block_K: int = 32, num_stages: int = 3):
    @T.prim_func
    def kernel(A: T.Tensor((M, K), T.float16), B: T.Tensor((K, N), T.float16), C: T.Tensor((M, N), T.float16)):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by):
            A_s = T.alloc_shared((block_M, block_K), T.float16)
            B_s = T.alloc_shared((block_K, block_N), T.float16)
            C_f = T.alloc_fragment((block_M, block_N), T.float32)
            T.clear(C_f)
            for ko in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
                T.copy(A[by * block_M, ko * block_K], A_s)
                T.copy(B[ko * block_K, bx * block_N], B_s)
                T.gemm(A_s, B_s, C_f)
            T.copy(C_f, C[by * block_M, bx * block_N])
    return kernel

if __name__ == "__main__":
    a = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
    b = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
    with set_autotune_inputs(a, b):  # omit output C because out_idx=[-1]
        best_kernel = matmul_lazy(1024, 1024, 1024)
    torch.testing.assert_close(best_kernel(a, b), ref_matmul(a, b), rtol=1e-2, atol=1e-2)
```

Passing any tunable argument explicitly at call time (e.g.
`matmul_lazy(1024, 1024, 1024, block_M=128)`) skips search and compiles via direct JIT.

## Eager `@tilelang.autotune`: `do_not_specialize` and `.compile(...)`

In eager mode, calling the decorated function tunes once per key, launches, and
returns output tensors. Pass `do_not_specialize=[...]` to exclude runtime args
(such as dynamic tensors or scalar multipliers) from the in-process tuning key,
and call `.compile(...)` to retrieve the winning `JITKernel` without launching:

```python
@tilelang.autotune(configs=[{"block": 128}, {"block": 256}], do_not_specialize=["A", "scale"], warmup=5, rep=20)
@tilelang.jit
def scale_eager(A, scale: float = 1.0, block: int = 128):
    M = T.dynamic("M")
    A: T.Tensor((M,), T.float16)
    Y = T.empty((M,), T.float16)
    with T.Kernel(T.ceildiv(M, block), threads=128) as bx:
        for i in T.Parallel(block):
            idx = bx * block + i
            if idx < M:
                Y[idx] = A[idx] * T.cast(scale, T.float16)
    return Y

# Inside `if __name__ == "__main__":` with `set_autotune_inputs(x1, 2.0)`:
# y1 = scale_eager(x1, 2.0)             # tunes once and executes
# best_k = scale_eager.compile(x1, 2.0) # returns winning JITKernel
# y2 = scale_eager(x2, 0.5)             # reuses winner without re-tuning
```

## Programmatic `AutoTuner` and `on_trial`

Pass a **plain Python factory** returning `@T.prim_func` (not a `JITImpl`) to
`AutoTuner.from_kernel`. Closure variables must be JSON-serializable scalars.
Use `on_trial` on `.run(...)` to record detached per-candidate outcomes (`"ok"`,
`"compile_error"`, `"benchmark_error"`, `"timeout"`, `"cache_hit"`):

```python
from tilelang.autotuner import AutoTuner

trials = []
result = (
    AutoTuner.from_kernel(plain_factory, CONFIGS)
    .set_compile_args(out_idx=[-1], target="cuda")
    .set_profile_args(ref_prog=ref_matmul, rtol=1e-2, atol=1e-2, backend="event")
    .run(warmup=5, rep=20, on_trial=trials.append)
)
```

`on_trial` is incompatible with `early_stop=True`. Filter illegal tile/SRAM/warp
configs offline before tuning per
[constraint-pruning.md](../../../tilelang-optimization-loop/references/constraint-pruning.md).

## Cache architecture and the `AutoTuner` cache-bypass trap

- **`AutoTuner` persistent cache bypass:** `AutoTuner.generate_cache_key()`
  returns `None` — **bypassing both persistent disk and in-memory `AutoTuner`
  result caching** — whenever `ref_prog`, `supply_prog`, `manual_check_prog`, or
  `with set_autotune_inputs(...)` (which installs a `supply_prog`) is supplied.
  `@tilelang.autotune` still memoizes `(best_kernel, best_config)` in its own
  in-process `_tuner_cache`, and underlying `tilelang.compile` calls **still hit
  the kernel binary disk cache** under `TILELANG_CACHE_DIR`.
- **Multi-directory `TILELANG_CACHE_DIR`:** accepts `os.pathsep`-separated roots
  (`TILELANG_CACHE_DIR=/writable/local:/shared/readonly`). Reads scan all roots
  in order; **only the first path** is used for writes and `.staging` cleanup and
  must be writable.
- **Toolchain-versioned kernel cache keys:** entries under
  `<root>/<version>/<platform>-<machine>/kernels/` hash TIR (`show_meta=True`),
  `out_idx`, target, execution backend, normalized `pass_configs`,
  `compile_flags`, and toolchain versions (set
  `TILELANG_KERNEL_CACHE_USE_LIB_STAMP=1` to also hash `libtilelang.so`).
- **Controls:** `TILELANG_DISABLE_CACHE=1` (all caches),
  `TILELANG_AUTO_TUNING_DISABLE_CACHE=1` (autotuner disk/memory cache),
  `TILELANG_AUTO_TUNING_CPU_COUNTS` / `TILELANG_AUTO_TUNING_MAX_CPU_COUNT`.

## Process-parallel compilation (`par_compile`)

Compile candidate sweeps across `spawn` worker processes directly into the disk
cache (`TILELANG_DISABLE_CACHE=0`, disk-cacheable backend such as `"tvm_ffi"` or
`"cython"`, and mandatory `if __name__ == "__main__":` guard):

```python
if __name__ == "__main__":
    cfgs = [(1024, 1024, 1024, 128, 128, 32, 2), (1024, 1024, 1024, 128, 128, 32, 3)]
    kernels = matmul_lazy.jit_impl.par_compile(cfgs, executor="process", num_workers=8)
    # Or directly from PrimFuncs:
    funcs = [matmul_lazy.jit_impl.get_tir(*c) for c in cfgs]
    kernels = tilelang.par_compile(funcs, out_idx=[-1], target="cuda", executor="process")
```
