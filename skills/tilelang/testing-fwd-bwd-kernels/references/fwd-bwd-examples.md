# Multi-Output Forward, Saved `lse`, and Atomic `float32` Backward

Use this pattern when forward emits an auxiliary backward intermediate (such as
log-sum-exp `lse`) via multi-output `out_idx=[-2, -1]` while backward scatters
partial gradients across CTAs into a preallocated `float32` buffer zeroed inside
`backward()`.

## Runnable TileLang pattern: scaled row softmax (`Out`, `LSE`) + atomic `dW`

Forward computes $P_{mn} = \exp(X_{mn} - \text{LSE}_m)$ and $O_{mn} = P_{mn} W_n$,
returning `(Out, LSE)` (`out_idx=[-2, -1]`) while the public `Function.forward`
returns `Out`. Using $\Delta_m = \sum_k O_{mk} dO_{mk}$, backward computes
$dX_{mn} = P_{mn}(W_n dO_{mn} - \Delta_m)$ per row CTA and accumulates
$dW_n = \sum_m P_{mn} dO_{mn}$ across row CTAs into a fresh `float32` buffer
(`out_idx=None`):

```python
import torch
from torch.autograd.function import once_differentiable
import tilelang
import tilelang.language as T

_TL_DTYPE = {torch.float16: T.float16, torch.bfloat16: T.bfloat16, torch.float32: T.float32}

@tilelang.jit(out_idx=[-2, -1])
def weighted_softmax_fwd(M: int, N: int, block_N: int = 128, dtype=T.float16):
    assert N <= block_N  # single-tile N illustration; tile across N for wider rows
    @T.prim_func
    def kernel(
        X: T.Tensor((M, N), dtype),
        W: T.Tensor((N,), dtype),
        Out: T.Tensor((M, N), dtype),
        LSE: T.Tensor((M,), T.float32),
    ):
        with T.Kernel(M, threads=128) as bx:
            x_f = T.alloc_fragment((1, block_N), T.float32)
            exp_f = T.alloc_fragment((1, block_N), T.float32)
            row_max = T.alloc_fragment((1,), T.float32)
            row_sum = T.alloc_fragment((1,), T.float32)

            for i, j in T.Parallel(1, block_N):
                x_f[i, j] = T.if_then_else(j < N, T.cast(X[bx, j], T.float32), -T.infinity(T.float32))
            T.reduce_max(x_f, row_max, dim=1, clear=True)

            for i, j in T.Parallel(1, block_N):
                exp_f[i, j] = T.if_then_else(j < N, T.exp(x_f[i, j] - row_max[i]), T.cast(0.0, T.float32))
            T.reduce_sum(exp_f, row_sum, dim=1, clear=True)

            for i in T.Parallel(1):
                LSE[bx] = row_max[i] + T.log(row_sum[i])
            for i, j in T.Parallel(1, block_N):
                if j < N:
                    p = exp_f[i, j] / row_sum[i]
                    Out[bx, j] = T.cast(p * T.cast(W[j], T.float32), dtype)
    return kernel

@tilelang.jit  # out_idx=None: caller preallocates dX and zeroed float32 dW_accum
def weighted_softmax_bwd(M: int, N: int, block_N: int = 128, dtype=T.float16):
    @T.prim_func
    def kernel(
        X: T.Tensor((M, N), dtype),
        W: T.Tensor((N,), dtype),
        Out: T.Tensor((M, N), dtype),
        LSE: T.Tensor((M,), T.float32),
        dOut: T.Tensor((M, N), dtype),
        dX: T.Tensor((M, N), dtype),
        dW_accum: T.Tensor((N,), T.float32),
    ):
        with T.Kernel(M, threads=128) as bx:
            prod = T.alloc_fragment((1, block_N), T.float32)
            delta = T.alloc_fragment((1,), T.float32)
            for i, j in T.Parallel(1, block_N):
                prod[i, j] = T.if_then_else(
                    j < N, T.cast(Out[bx, j], T.float32) * T.cast(dOut[bx, j], T.float32), T.cast(0.0, T.float32)
                )
            T.reduce_sum(prod, delta, dim=1, clear=True)

            for i, j in T.Parallel(1, block_N):
                if j < N:
                    p = T.exp(T.cast(X[bx, j], T.float32) - LSE[bx])
                    dout = T.cast(dOut[bx, j], T.float32)
                    dX[bx, j] = T.cast(p * (dout * T.cast(W[j], T.float32) - delta[i]), dtype)
                    T.atomic_add(dW_accum[j], p * dout)
    return kernel

class WeightedSoftmaxFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        M, N = x.shape
        block_N = max(32, 1 << (N - 1).bit_length())
        out, lse = weighted_softmax_fwd(M, N, block_N, _TL_DTYPE[x.dtype])(x, w)
        ctx.save_for_backward(x, w, out, lse)
        ctx.block_N = block_N
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, dout):
        x, w, out, lse = ctx.saved_tensors
        M, N = x.shape
        dout = dout.contiguous()
        dx = torch.empty_like(x)
        dw_accum = torch.zeros(N, dtype=torch.float32, device=x.device)  # zeroed every call!
        weighted_softmax_bwd(M, N, ctx.block_N, _TL_DTYPE[x.dtype])(x, w, out, lse, dout, dx, dw_accum)
        return (
            dx if ctx.needs_input_grad[0] else None,
            dw_accum.to(w.dtype) if ctx.needs_input_grad[1] else None,
        )
```

## Multi-kernel online-softmax / FlashAttention backward contract

Full attention operators split backward across dedicated kernels while obeying
the exact same saved-`lse` and `float32` atomic ownership rules:

| Phase | Computation | Buffer & convention contract |
| --- | --- | --- |
| Forward (`out_idx` includes `lse`) | `(O, lse)` | Match natural `log` (`T.exp`) vs base-2 `log2 * log2(e)` (`T.exp2`) across fwd and bwd |
| Preprocess | `Delta = rowsum(O * dO)` | `float32` vector of length `(B, H, Q)` computed before main backward |
| Main backward | Recompute `P`, write `dK`/`dV`, accumulate `dQ` | KV-partitioned CTAs own `(dK, dV)` directly and `T.atomic_add` into zeroed `float32` `dQ_accum` (use `use_tma=True` on SM90+ tile regions when eligible) |
| Postprocess | Cast/repack `dQ_accum -> dQ` | Convert `float32` `dQ_accum` to `Q.dtype`; include zeroing + postprocess in total backward timing |

Consult complete upstream implementations in a matching checkout when building
attention variants: `examples/flash_attention/example_mha_bwd_bhsd.py`,
`examples/linear_attention/example_linear_attn_bwd.py`, and
`examples/attention_sink/example_mha_sink_bwd_bhsd.py`.
