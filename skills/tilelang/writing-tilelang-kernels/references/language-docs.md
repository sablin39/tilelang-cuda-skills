# Programming Models and Execution Contracts

Use this reference to choose between lazy PrimFunc factories and eager
`@tilelang.jit`, configure function-level build options, and emit kernel source
on headless machines.

## Lazy PrimFunc factory: specialize, compile, launch

```python
import torch
import tilelang
import tilelang.language as T

@tilelang.jit(out_idx=[-1])
def scale_factory(N: int, scale: float, block: int = 256):
    @T.prim_func
    def kernel(
        X: T.Tensor((N,), T.float16),
        Y: T.Tensor((N,), T.float16),
    ):
        with T.Kernel(T.ceildiv(N, block), threads=128) as bx:
            for i in T.Parallel(block):
                idx = bx * block + i
                if idx < N:
                    Y[idx] = X[idx] * T.cast(scale, T.float16)
    return kernel

if __name__ == "__main__":
    x = torch.randn(1000, device="cuda", dtype=torch.float16)
    tir = scale_factory.get_tir(1000, 2.5)
    kernel = scale_factory(1000, 2.5)
    torch.testing.assert_close(kernel(x), x * 2.5, rtol=1e-2, atol=1e-2)
```

- Outer arguments specialize the TIR template and must be hashable (`tuple`,
  `int`, `float`, `str`, `bool` — never `list` or `dict`).
- `out_idx=[-1]` allocates and returns the listed parameters, removing them from
  the launch call. Omit `out_idx` when passing preallocated mutable buffers.
- `T.empty` can also allocate and return outputs directly inside `@T.prim_func`
  (`Y = T.empty((N,), T.float16)` ... `return Y`). That sets output indices on
  the `PrimFunc` automatically — **do not** combine returned `T.empty` buffers
  with `out_idx=...` (raises `ValueError: Out index conflict`).

## Eager `@tilelang.jit`: `T.const` + `T.empty`

```python
import torch
import tilelang
import tilelang.language as T

@tilelang.jit
def add_eager(A, B, block: int = 256):
    M, N = T.const("M, N")
    A: T.Tensor((M, N), T.float16)
    B: T.Tensor((M, N), T.float16)
    C = T.empty((M, N), T.float16)
    with T.Kernel(T.ceildiv(N, block), M, threads=128) as (bx, by):
        for j in T.Parallel(block):
            col = bx * block + j
            if col < N:
                C[by, col] = A[by, col] + B[by, col]
    return C

if __name__ == "__main__":
    a = torch.randn(64, 300, device="cuda", dtype=torch.float16)
    b = torch.randn_like(a)
    torch.testing.assert_close(add_eager(a, b), a + b)
    # Inspection/compilation requires concrete tensors OR explicit T.const kwargs:
    tir = add_eager.get_tir(a, b)          # or add_eager.get_tir(M=64, N=300)
    compiled = add_eager.compile(a, b)     # returns JITKernel without launching
```

Key eager contracts:

- **Direct `T.const` binding rule:** every `T.const` variable must appear
  **directly** as an element of at least one annotated buffer's shape or stride
  (e.g. `A: T.Tensor((M, N), ...)`). Using a `T.const` variable only inside
  compound expressions such as `(M * 2,)` raises `RuntimeError` during phase-1
  template matching; bind a dedicated `T.const` variable for the actual buffer
  dimension instead.
- **Phase-2 inspection and compilation:** calling `add_eager.get_tir()` or
  `add_eager.compile()` with no arguments fails because `M` and `N` are unbound.
  Pass representative tensors (`add_eager.get_tir(a, b)`) or keyword overrides
  (`add_eager.get_tir(M=64, N=300)`).
- **`T.const` vs `T.dynamic`:** `T.const("M, N")` specializes and caches one
  binary per distinct `(M, N)`. `M = T.dynamic("M")` compiles a single binary
  whose symbolic dimension is bound at launch. Neither makes strides dynamic:
  `T.Tensor` assumes contiguous layout unless `T.StridedTensor` is declared.
- Never pass `out_idx` to an eager `@tilelang.jit` function (`T.empty` owns
  output allocation and is uninitialized until written).

## In-body compiler annotations and Python constructs

- **`T.annotate_pass_configs(configs)` and `T.annotate_compile_flags(flags)`:**
  attach `PassConfigKey` dictionaries or device compiler flags (e.g.
  `T.annotate_pass_configs({tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True})`,
  `T.annotate_compile_flags(["--ptxas-options=--verbose"])`) directly inside a
  `@T.prim_func` or eager `@tilelang.jit` body. External `pass_configs` passed
  to `@tilelang.jit` or `tilelang.compile` override function-level keys;
  `compile_flags` are concatenated.
- **Compile-time Python unrolling:** ordinary Python `for` loops over `list`,
  `tuple`, `enumerate`, and `zip`, as well as list/dict/set/generator
  comprehensions, evaluate at IR construction time (loop `else` clauses are
  rejected, and comprehension variables do not leak). Use `T.serial`,
  `T.unroll`, `T.Parallel`, and `T.Pipelined` for device loops, and `@T.macro`
  for reusable DSL blocks.

## Targets, execution backends, and headless `compile_only`

`target` selects device code generation; `execution_backend` (`"auto"`,
`"tvm_ffi"`, `"cython"`, `"nvrtc"`, `"torch"`, `"cutedsl"`, `"pto"`) selects the
build/launch adapter.

Bare `target="cuda"` and `target="auto"` query `torch.cuda` to determine the SM
architecture and **raise `ValueError` when no live GPU is available** (preventing
silent fallback to an older SM). On headless or cross-compile hosts, pin
`target={"kind": "cuda", "arch": "sm_90a"}` (or `sm_80`, `sm_100a`, `sm_120a`).
To emit kernel source without building a host binary or touching a GPU, use
`tilelang.tools.compile_only`:

```python
from tilelang.tools.compile_only import compile_kernel_source
cuda_src = compile_kernel_source(scale_factory.get_tir(1000, 2.5), target={"kind": "cuda", "arch": "sm_90a"})
```

```bash
python -I -m tilelang.tools.compile_only --target '{"kind":"cuda","arch":"sm_90a"}' --output_file kernel.cu example.py
```

`example.py` is imported without launching; `compile_only` discovers the first
`@tilelang.jit` (with zero-arg `get_tir()`) or `PrimFunc`. For IR pass traces
(`TL_LOWER_TRACE`) and layout plots, see
[compiler-tools.md](../../debugging-tilelang-programs/references/compiler-tools.md).
