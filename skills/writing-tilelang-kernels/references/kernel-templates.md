# TileLang Kernel Templates

Runnable CUDA templates covering direct `T.Parallel` elementwise kernels (both
lazy factory and eager `T.const` + `T.empty`), tail-masked row reductions with
`clear=False`, and pipelined Tensor Core GEMMs with `float32`-accumulated
reference checks.

---

## 1. 1D Elementwise — Direct `T.Parallel` (PrimFunc Factory)

Pure elementwise kernels read and write global memory directly inside
`T.Parallel`; staging through shared memory adds unnecessary barriers and SRAM
traffic.

```python
import torch
import tilelang
import tilelang.language as T

@tilelang.jit(out_idx=[-1])
def vector_scale(N: int, block_size: int = 256, scale_val: float = 2.0, dtype=T.float16):
    @T.prim_func
    def kernel(
        X: T.Tensor((N,), dtype),
        Y: T.Tensor((N,), dtype),
    ):
        with T.Kernel(T.ceildiv(N, block_size), threads=128) as bx:
            for i in T.Parallel(block_size):
                idx = bx * block_size + i
                if idx < N:
                    Y[idx] = X[idx] * T.cast(scale_val, dtype)
    return kernel

if __name__ == "__main__":
    N = 4109  # non-multiple tail check
    x = torch.randn(N, dtype=torch.float16, device="cuda")
    kernel = vector_scale(N, block_size=256, scale_val=2.0)
    y = kernel(x)
    torch.testing.assert_close(y, x * 2.0, rtol=1e-2, atol=1e-2)
    print(f"vector_scale latency: {kernel.get_profiler().do_bench():.4f} ms")
```

---

## 2. 2D Elementwise — Numerically Stable Softplus (Eager `@tilelang.jit`)

Uses idiomatic eager `T.const("M, N")` + `T.empty` and direct 2D `T.Parallel`
with `float32` intermediate math for extreme finite inputs.

```python
import torch
import tilelang
import tilelang.language as T

@tilelang.jit
def softplus_eager(X, block_M: int = 32, block_N: int = 64, accum_dtype=T.float32):
    M, N = T.const("M, N")
    X: T.Tensor((M, N), T.float16)
    Y = T.empty((M, N), T.float16)

    with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by):
        for i, j in T.Parallel(block_M, block_N):
            row = by * block_M + i
            col = bx * block_N + j
            if row < M and col < N:
                val = T.cast(X[row, col], accum_dtype)
                out = T.max(val, T.cast(0.0, accum_dtype)) + T.log1p(T.exp(-T.abs(val)))
                Y[row, col] = T.cast(out, T.float16)
    return Y

if __name__ == "__main__":
    M, N = 1000, 2053
    x = torch.randn(M, N, dtype=torch.float16, device="cuda")
    x[0, :5] = torch.tensor([-100.0, -20.0, 0.0, 20.0, 100.0], dtype=x.dtype, device=x.device)
    y = softplus_eager(x)
    ref = torch.nn.functional.softplus(x.float()).to(x.dtype)
    torch.testing.assert_close(y, ref, rtol=5e-2, atol=5e-2)
    kernel = softplus_eager.compile(x)
    print(f"softplus_eager latency: {kernel.get_profiler().do_bench():.4f} ms")
```

---

## 3. Row Reduction — Tail-Masked Row Sum and Row Max

Demonstrates the two mandatory loop-reduction contracts:
1. Mask out-of-bounds tail columns with the exact algebraic identity (`0` for
   `reduce_sum`, `-T.infinity(accum_dtype)` for `reduce_max`).
2. Pass `clear=False` to `T.reduce_sum` and `T.reduce_max` inside the tile loop
   so prior iterations are accumulated rather than overwritten.

```python
import torch
import tilelang
import tilelang.language as T

@tilelang.jit(out_idx=[-2, -1])
def row_sum_and_max(M: int, N: int, block_M: int = 32, block_N: int = 128,
                    dtype=T.float16, accum_dtype=T.float32):
    @T.prim_func
    def kernel(
        A: T.Tensor((M, N), dtype),
        OutSum: T.Tensor((M,), accum_dtype),
        OutMax: T.Tensor((M,), accum_dtype),
    ):
        with T.Kernel(T.ceildiv(M, block_M), threads=128) as bx:
            sum_tile = T.alloc_fragment((block_M, block_N), accum_dtype)
            max_tile = T.alloc_fragment((block_M, block_N), accum_dtype)
            row_sum = T.alloc_fragment((block_M,), accum_dtype)
            row_max = T.alloc_fragment((block_M,), accum_dtype)

            T.clear(row_sum)
            T.fill(row_max, -T.infinity(accum_dtype))

            for ko in T.serial(T.ceildiv(N, block_N)):
                for i, j in T.Parallel(block_M, block_N):
                    row = bx * block_M + i
                    col = ko * block_N + j
                    in_bounds = (row < M) and (col < N)
                    val = T.if_then_else(in_bounds, T.cast(A[row, col], accum_dtype), T.cast(0.0, accum_dtype))
                    sum_tile[i, j] = val
                    max_tile[i, j] = T.if_then_else(in_bounds, val, -T.infinity(accum_dtype))

                T.reduce_sum(sum_tile, row_sum, dim=1, clear=False)
                T.reduce_max(max_tile, row_max, dim=1, clear=False)

            for i in T.Parallel(block_M):
                row = bx * block_M + i
                if row < M:
                    OutSum[row] = row_sum[i]
                    OutMax[row] = row_max[i]
    return kernel

if __name__ == "__main__":
    M, N = 500, 1000  # N is not divisible by block_N=128; negative rows test -inf tail padding
    a = torch.randn(M, N, dtype=torch.float16, device="cuda") - 4.0
    kernel = row_sum_and_max(M, N)
    out_sum, out_max = kernel(a)
    torch.testing.assert_close(out_sum, a.float().sum(dim=1), rtol=1e-3, atol=1e-2)
    torch.testing.assert_close(out_max, a.float().amax(dim=1), rtol=1e-3, atol=1e-3)
    print("row_sum_and_max: PASSED")
```

---

## 4. GEMM — Minimal Pipelined Matmul

Standard tiled `C = A @ B` with shared-memory staging, inferred software
pipelining, and `float32` Tensor Core accumulation.

```python
import torch
import tilelang
import tilelang.language as T

@tilelang.jit(out_idx=[-1])
def matmul(M: int, N: int, K: int, block_M: int = 128, block_N: int = 128,
           block_K: int = 32, num_stages: int = 3, dtype=T.float16, accum_dtype=T.float32):
    @T.prim_func
    def kernel(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((K, N), dtype),
        C: T.Tensor((M, N), dtype),
    ):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by):
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)

            T.clear(C_local)
            for ko in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
                T.copy(A[by * block_M, ko * block_K], A_shared)
                T.copy(B[ko * block_K, bx * block_N], B_shared)
                T.gemm(A_shared, B_shared, C_local)

            T.copy(C_local, C[by * block_M, bx * block_N])
    return kernel

if __name__ == "__main__":
    M, N, K = 1024, 1024, 1024
    a = torch.randn(M, K, dtype=torch.float16, device="cuda")
    b = torch.randn(K, N, dtype=torch.float16, device="cuda")
    kernel = matmul(M, N, K)
    c = kernel(a, b)
    ref = (a.float() @ b.float()).to(c.dtype)
    torch.testing.assert_close(c, ref, rtol=1e-2, atol=1e-2)
    latency = kernel.get_profiler().do_bench()
    print(f"matmul: {latency:.4f} ms, {2 * M * N * K / latency * 1e-9:.2f} TFLOPS")
```

---

## 5. GEMM + Epilogue Fusion — In-Register Sigmoid

Applies `sigmoid` directly to the `float32` accumulator fragment before writing
back to global memory, avoiding an extra global round-trip.

```python
import torch
import tilelang
import tilelang.language as T

@tilelang.jit(out_idx=[-1])
def matmul_sigmoid(M: int, N: int, K: int, block_M: int = 128, block_N: int = 128,
                   block_K: int = 32, num_stages: int = 3, dtype=T.float16, accum_dtype=T.float32):
    @T.prim_func
    def kernel(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((K, N), dtype),
        C: T.Tensor((M, N), dtype),
    ):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by):
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)

            T.clear(C_local)
            for ko in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
                T.copy(A[by * block_M, ko * block_K], A_shared)
                T.copy(B[ko * block_K, bx * block_N], B_shared)
                T.gemm(A_shared, B_shared, C_local)

            for i, j in T.Parallel(block_M, block_N):
                C_local[i, j] = T.sigmoid(C_local[i, j])

            T.copy(C_local, C[by * block_M, bx * block_N])
    return kernel

if __name__ == "__main__":
    M, N, K = 512, 512, 256
    a = torch.randn(M, K, dtype=torch.float16, device="cuda")
    b = torch.randn(K, N, dtype=torch.float16, device="cuda")
    kernel = matmul_sigmoid(M, N, K)
    c = kernel(a, b)
    ref = torch.sigmoid(a.float() @ b.float()).to(c.dtype)
    torch.testing.assert_close(c, ref, rtol=1e-2, atol=1e-2)
    print("matmul_sigmoid: PASSED")
```

---

## 6. Dynamic-Shape GEMM (`T.dynamic`)

Binds symbolic `M, N, K = T.dynamic("M, N, K")` once so a single compiled binary
serves varying runtime matrix sizes without recompilation.

```python
import torch
import tilelang
import tilelang.language as T

@tilelang.jit(out_idx=[-1])
def dynamic_matmul(block_M: int = 128, block_N: int = 128, block_K: int = 32,
                   num_stages: int = 2, dtype=T.float16, accum_dtype=T.float32):
    M, N, K = T.dynamic("M, N, K")

    @T.prim_func
    def kernel(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((K, N), dtype),
        C: T.Tensor((M, N), dtype),
    ):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by):
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)

            T.clear(C_local)
            for ko in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
                T.copy(A[by * block_M, ko * block_K], A_shared)
                T.copy(B[ko * block_K, bx * block_N], B_shared)
                T.gemm(A_shared, B_shared, C_local)

            T.copy(C_local, C[by * block_M, bx * block_N])
    return kernel

if __name__ == "__main__":
    kernel = dynamic_matmul()
    profiler = kernel.get_profiler()

    for M, N, K in [(256, 256, 256), (500, 1000, 256), (1024, 1024, 1024)]:
        a = torch.randn(M, K, dtype=torch.float16, device="cuda")
        b = torch.randn(K, N, dtype=torch.float16, device="cuda")
        # Dynamic-shape profiler checks require explicit input_tensors:
        profiler.assert_allclose(
            lambda x, y: (x.float() @ y.float()).to(x.dtype),
            input_tensors=[a, b],
            rtol=1e-2,
            atol=1e-2,
        )

    M, N, K = 1024, 1024, 1024
    latency = profiler.do_bench(dynamic_symbolic_constraints={"M": M, "N": N, "K": K})
    print(f"dynamic_matmul ({M}x{N}x{K}): {latency:.4f} ms")
```

---

## 7. GEMM with Transposed B (`C = A @ B^T`)

Common in linear layers (`X @ W^T`) and attention (`Q @ K^T`): `B` is stored as
`(N, K)` and multiplied with `transpose_B=True`.

```python
import torch
import tilelang
import tilelang.language as T

@tilelang.jit(out_idx=[-1])
def matmul_nt(M: int, N: int, K: int, block_M: int = 128, block_N: int = 128,
              block_K: int = 32, num_stages: int = 3, dtype=T.float16, accum_dtype=T.float32):
    @T.prim_func
    def kernel(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((N, K), dtype),
        C: T.Tensor((M, N), dtype),
    ):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by):
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_N, block_K), dtype)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)

            T.clear(C_local)
            for ko in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
                T.copy(A[by * block_M, ko * block_K], A_shared)
                T.copy(B[bx * block_N, ko * block_K], B_shared)
                T.gemm(A_shared, B_shared, C_local, transpose_B=True)

            T.copy(C_local, C[by * block_M, bx * block_N])
    return kernel

if __name__ == "__main__":
    M, N, K = 1024, 1024, 1024
    a = torch.randn(M, K, dtype=torch.float16, device="cuda")
    b = torch.randn(N, K, dtype=torch.float16, device="cuda")
    kernel = matmul_nt(M, N, K)
    c = kernel(a, b)
    ref = (a.float() @ b.float().t()).to(c.dtype)
    torch.testing.assert_close(c, ref, rtol=1e-2, atol=1e-2)
    latency = kernel.get_profiler().do_bench()
    print(f"matmul_nt: {latency:.4f} ms, {2 * M * N * K / latency * 1e-9:.2f} TFLOPS")
```

---

## Validation Tolerances and Throughput Accounting

| Operation class | Typical `rtol` | Typical `atol` | Reference rule |
| --- | --- | --- | --- |
| `fp16` / `bf16` GEMM (+ epilogue) | `1e-2` | `1e-2` | Compute reference matmul in `float32`, then cast to output dtype |
| `fp16` transcendental elementwise | `5e-2` | `5e-2` | Evaluate `exp` / `log1p` / `sigmoid` reference in `float32` |
| `float32` accumulated reduction | `1e-3` | `1e-2` | Accumulate reference in `float32` (`a.float().sum(dim=...)`) |
| Exact / simple scaling (`fp16`) | `1e-2` | `1e-2` | Match scalar constant rounding |

For dense GEMM (`M x N x K`), compute throughput from `do_bench()` latency in
milliseconds as `tflops = 2 * M * N * K / latency_ms * 1e-9`.
