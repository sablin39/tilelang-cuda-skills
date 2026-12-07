# Gradient Testing Patterns

Runnable `torch.autograd.Function` GEMM template preserving input dtypes and
`ctx.needs_input_grad` guards, paired with a reusable `compare_backward` helper.

## 1. Dtype-Preserving Matmul Forward + Backward

```python
import torch
from torch.autograd.function import once_differentiable
import tilelang
import tilelang.language as T

_TL_DTYPE = {
    torch.float16: T.float16,
    torch.bfloat16: T.bfloat16,
    torch.float32: T.float32,
}

@tilelang.jit(out_idx=[-1])
def matmul_fwd(M: int, N: int, K: int, block_M: int = 128, block_N: int = 128,
               block_K: int = 32, dtype=T.float16, accum_dtype=T.float32):
    @T.prim_func
    def kernel(A: T.Tensor((M, K), dtype), B: T.Tensor((K, N), dtype), C: T.Tensor((M, N), dtype)):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by):
            A_s = T.alloc_shared((block_M, block_K), dtype)
            B_s = T.alloc_shared((block_K, block_N), dtype)
            C_f = T.alloc_fragment((block_M, block_N), accum_dtype)
            T.clear(C_f)
            for ko in T.Pipelined(T.ceildiv(K, block_K), num_stages=2):
                T.copy(A[by * block_M, ko * block_K], A_s)
                T.copy(B[ko * block_K, bx * block_N], B_s)
                T.gemm(A_s, B_s, C_f)
            T.copy(C_f, C[by * block_M, bx * block_N])
    return kernel

@tilelang.jit(out_idx=[-1])
def matmul_dA(M: int, K: int, N: int, block_M: int = 128, block_N: int = 128,
              block_K: int = 32, dtype=T.float16, accum_dtype=T.float32):
    """dA = dC @ B^T where dC is (M, N) and B is (K, N)."""
    @T.prim_func
    def kernel(dC: T.Tensor((M, N), dtype), B: T.Tensor((K, N), dtype), dA: T.Tensor((M, K), dtype)):
        with T.Kernel(T.ceildiv(K, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by):
            dC_s = T.alloc_shared((block_M, block_K), dtype)
            B_s = T.alloc_shared((block_N, block_K), dtype)
            dA_f = T.alloc_fragment((block_M, block_N), accum_dtype)
            T.clear(dA_f)
            for ko in T.Pipelined(T.ceildiv(N, block_K), num_stages=2):
                T.copy(dC[by * block_M, ko * block_K], dC_s)
                T.copy(B[bx * block_N, ko * block_K], B_s)
                T.gemm(dC_s, B_s, dA_f, transpose_B=True)
            T.copy(dA_f, dA[by * block_M, bx * block_N])
    return kernel

@tilelang.jit(out_idx=[-1])
def matmul_dB(K: int, N: int, M: int, block_M: int = 128, block_N: int = 128,
              block_K: int = 32, dtype=T.float16, accum_dtype=T.float32):
    """dB = A^T @ dC where A is (M, K) and dC is (M, N)."""
    @T.prim_func
    def kernel(A: T.Tensor((M, K), dtype), dC: T.Tensor((M, N), dtype), dB: T.Tensor((K, N), dtype)):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(K, block_M), threads=128) as (bx, by):
            A_s = T.alloc_shared((block_K, block_M), dtype)
            dC_s = T.alloc_shared((block_K, block_N), dtype)
            dB_f = T.alloc_fragment((block_M, block_N), accum_dtype)
            T.clear(dB_f)
            for ko in T.Pipelined(T.ceildiv(M, block_K), num_stages=2):
                T.copy(A[ko * block_K, by * block_M], A_s)
                T.copy(dC[ko * block_K, bx * block_N], dC_s)
                T.gemm(A_s, dC_s, dB_f, transpose_A=True)
            T.copy(dB_f, dB[by * block_M, bx * block_N])
    return kernel

class TileLangMatmul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        if A.dtype != B.dtype or A.dtype not in _TL_DTYPE:
            raise TypeError(f"Unsupported input dtypes: {A.dtype}, {B.dtype}")
        M, K = A.shape
        K2, N = B.shape
        assert K == K2, f"Inner dimensions must match: {K} != {K2}"

        A_c, B_c = A.contiguous(), B.contiguous()
        tl_dtype = _TL_DTYPE[A.dtype]
        C = matmul_fwd(M, N, K, dtype=tl_dtype)(A_c, B_c)
        ctx.save_for_backward(A_c, B_c)
        ctx.tl_dtype = tl_dtype
        return C

    @staticmethod
    @once_differentiable
    def backward(ctx, dC: torch.Tensor):
        A, B = ctx.saved_tensors
        M, K = A.shape
        _, N = B.shape
        dC_c = dC.to(A.dtype).contiguous()
        dA = matmul_dA(M, K, N, dtype=ctx.tl_dtype)(dC_c, B) if ctx.needs_input_grad[0] else None
        dB = matmul_dB(K, N, M, dtype=ctx.tl_dtype)(A, dC_c) if ctx.needs_input_grad[1] else None
        return dA, dB
```

## 2. Reusable Reference-Based Comparison Helper

`compare_backward` clones tensor inputs onto independent graphs, asserts forward
agreement, feeds identical random upstream gradients (optionally non-contiguous),
and compares every differentiable input gradient via `torch.autograd.grad`:

```python
def compare_backward(custom_fn, ref_fn, args, *, rtol=1e-2, atol=1e-2, noncontiguous_grad=False):
    def clone_args():
        return tuple(
            x.detach().clone().requires_grad_(x.requires_grad) if isinstance(x, torch.Tensor) else x
            for x in args
        )

    c_args, r_args = clone_args(), clone_args()
    c_out, r_out = custom_fn(*c_args), ref_fn(*r_args)
    torch.testing.assert_close(c_out, r_out, rtol=rtol, atol=atol)

    c_outs = (c_out,) if isinstance(c_out, torch.Tensor) else tuple(c_out)
    r_outs = (r_out,) if isinstance(r_out, torch.Tensor) else tuple(r_out)
    upstream = []
    for y in c_outs:
        g = torch.randn_like(y)
        if noncontiguous_grad and g.ndim >= 2:
            g = torch.randn(y.shape[::-1], device=y.device, dtype=y.dtype).permute(*range(y.ndim - 1, -1, -1))
        upstream.append(g)

    c_ins = tuple(x for x in c_args if isinstance(x, torch.Tensor) and x.requires_grad)
    r_ins = tuple(x for x in r_args if isinstance(x, torch.Tensor) and x.requires_grad)
    c_grads = torch.autograd.grad(c_outs, c_ins, tuple(upstream), allow_unused=True)
    r_grads = torch.autograd.grad(r_outs, r_ins, tuple(upstream), allow_unused=True)
    for idx, (got, want) in enumerate(zip(c_grads, r_grads)):
        if got is None or want is None:
            assert got is want, f"gradient {idx}: None mismatch ({got is None} vs {want is None})"
        else:
            torch.testing.assert_close(got, want, rtol=rtol, atol=atol)

if __name__ == "__main__":
    # Nonsquare shape, multiple dtypes, partial requires_grad, non-contiguous dO, and repeated calls:
    M, N, K = 256, 384, 192
    for dtype in (torch.float16, torch.bfloat16):
        for req_a, req_b in ((True, True), (True, False), (False, True)):
            A = torch.randn(M, K, device="cuda", dtype=dtype, requires_grad=req_a)
            B = torch.randn(K, N, device="cuda", dtype=dtype, requires_grad=req_b)
            ref = lambda x, y: (x.float() @ y.float()).to(x.dtype)
            compare_backward(TileLangMatmul.apply, ref, (A, B), rtol=2e-2, atol=2e-2, noncontiguous_grad=True)
            compare_backward(TileLangMatmul.apply, ref, (A, B), rtol=2e-2, atol=2e-2)
    print("TileLangMatmul fwd+bwd checks: PASSED")
```
