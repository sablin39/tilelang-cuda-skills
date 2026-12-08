# Runtime Twins and Paired Forward/Backward Verification

Use `@runtime.module` and `@runtime.func` to bind executable **TileLang** or **pinned CuTe / CUTLASS C++** kernels to an authored TileFoundry `@module`, so `tilefoundry check` and `evaluator.evaluate` validate every swapped boundary against the HIR specification.

## 1. Twin a single or tuple-returning `@module` (TileLang or CuTe C++)

Suppose `rms_norm_quant.py` defines an authored HIR module `Fused` with entry function:

```python
rms_norm_quant(a: Tensor[(ROWS, H), "bf16"], gamma: ConstTensor[(1, H), "bf16"])
  -> (Tensor[(ROWS, H), "fp8e4m3"], Tensor[(ROWS, BLOCKS), "f32"])
```

Wrap the executable kernel with `runtime.module(Fused)` and `runtime.func`:

```python
import torch
import tilelang
import tilelang.language as T
from tilefoundry import runtime
from rms_norm_quant import BLOCK, BLOCKS, EPS, FP8_MAX, H, ROWS, Fused


@tilelang.jit
def _build_rmsnorm_quant():
    @T.prim_func
    def main(
        A: T.Tensor((ROWS, H), "bfloat16"),
        G: T.Tensor((1, H), "bfloat16"),
        Q: T.Tensor((ROWS, H), "float8_e4m3"),
        S: T.Tensor((ROWS, BLOCKS), "float32"),
    ):
        with T.Kernel(ROWS, threads=128) as bx:
            a_f = T.alloc_fragment((H,), "float32")
            g_bf = T.alloc_fragment((H,), "bfloat16")
            sq = T.alloc_fragment((H,), "float32")
            red = T.alloc_fragment((1,), "float32")
            n_b = T.alloc_fragment((BLOCKS, BLOCK), "float32")
            am = T.alloc_fragment((BLOCKS,), "float32")

            for i in T.Parallel(H):
                a_f[i] = T.cast(A[bx, i], "float32")
                g_bf[i] = G[0, i]
            for i in T.Parallel(H):
                sq[i] = a_f[i] * a_f[i]
            T.reduce_sum(sq, red, dim=0)
            inv = T.rsqrt(red[0] / H + EPS)
            for b, i in T.Parallel(BLOCKS, BLOCK):
                normed = T.cast(a_f[b * BLOCK + i] * inv, "bfloat16") * g_bf[b * BLOCK + i]
                n_b[b, i] = T.cast(normed, "float32")
            T.reduce_absmax(n_b, am, dim=1)
            for b in T.Parallel(BLOCKS):
                S[bx, b] = am[b] * (1.0 / FP8_MAX)
            for b, i in T.Parallel(BLOCKS, BLOCK):
                val = T.clamp(n_b[b, i] / (am[b] * (1.0 / FP8_MAX)), -FP8_MAX, FP8_MAX)
                Q[bx, b * BLOCK + i] = T.cast(val, "float8_e4m3")

    return main


_kernel = _build_rmsnorm_quant()


@runtime.module(Fused)
class FastTwin:
    @runtime.func
    def rms_norm_quant(self, a: torch.Tensor, gamma: torch.Tensor):
        quant = torch.empty((ROWS, H), dtype=torch.float8_e4m3fn, device=a.device)
        scale = torch.empty((ROWS, BLOCKS), dtype=torch.float32, device=a.device)
        _kernel(a, gamma, quant, scale)
        return quant, scale
```

The exact same `@runtime.module(Fused)` wrapper applies to a **pinned CuTe / CUTLASS C++** kernel compiled with `torch.utils.cpp_extension.load_inline` (see [cute-cutlass-cpp.md](../../cuda_skill/references/cute-cutlass-cpp.md)): call `ext.rms_norm_quant(a, gamma, quant, scale)` inside `@runtime.func` and return `(quant, scale)`.

### Running `tilefoundry check`

Every output requires at least one explicit `--fn` predicate (`equal`, `allclose`, `ulp`, `rel_l2`, `max_abs`, `max_rel`, `cosine`, `nan_inf`):

```bash
tilefoundry check twin.py:FastTwin --inputs random --weights random \
  --out 'output[0]' --fn equal \
  --out 'output[1]' --fn allclose --atol 1e-6 --rtol 1e-6 \
  --json runs/runtime-check.json
```

### Runtime-twin rules and pitfalls

- **Automatic local shard projection**: On sharded `@module`s, `@runtime.module` automatically projects incoming `ShardTensor` activations and `ConstTensor` weights to the unit's local `torch.Tensor` slice (`to_local` / `weight_of`) before calling `@runtime.func`, and re-wraps local `torch.Tensor` outputs according to the declared `ShardLayout` (`from_local`). Kernel bodies always operate on plain `torch.Tensor`s.
- **One-to-one coverage**: A `@runtime.module` class must provide a `@runtime.func` for every semantic `@func` and matching child runtime twin classes (or `ModuleList`s) for every child slot on the authored `@module`.
- **`tilefoundry check` on multi-unit sharded steps**: `tilefoundry check` requires single-tensor (`torch.Tensor`) entry outputs and rejects multi-unit `ShardTensor` return values directly. To gate a multi-GPU sharded `@module` with `tilefoundry check`, wrap it in a thin transparent `CheckStep` `@module` that `tf.reshard`s its return tensor(s) to an all-`Broadcast()` layout (which canonicalizes to unsharded `Layout` while still executing every sharded child `@module` and `Reshard` collective underneath), mirror the child `@runtime.module` hierarchy 1-to-1 on `RuntimeCheckStep`, and assert on `--json <path>` pass status rather than diffing stdout text (`ref_norm` formatting can drift by 1 ULP across SM90 vs SM100/SM103 GPUs).
- **Structured inputs vs `--inputs random`**: `--inputs random` draws unconstrained random tensors. For kernels taking structured tables or discrete indices (rotary `cos`/`sin` caches, sorted expert offsets, valid token masks), generate valid tensors and pass `--inputs files:in0.pt,in1.pt` (repeating `--expected out0.pt --expected out1.pt` when comparing against saved references; never comma-join `--expected`).
- **Deriving honest `bf16` tolerances**: One `f32 -> bf16` round-to-nearest step is at most $2^{-9} \approx 1.95 \times 10^{-3}$. For reduction-order-only differences with one landing, `--fn ulp --max 1` is sharper than loosening `rtol`; for $n$ serial `bf16` landings, scale `rtol` by $\approx 2^{-9}\sqrt{n}$ and use `atol` for near-zero elements.

## 2. Paired forward/backward and sharded-step verification

When swapping a differentiable opaque `@module` (registered with `@autodiff.register(ChildModule)`), validate **both** the HIR differentiation contract and the executable autograd wrapper:

1. **Verify the differentiated HIR graph (including sharded `ModuleList` loops)** against PyTorch autograd using `differentiate` + `evaluator.evaluate`:

```python
import torch
from tilefoundry.dsl import differentiate
from tilefoundry.interfaces import evaluator
from tilefoundry.passes.transforms.differentiate import saved_values

# Differentiate the composite step (optionally testing --recompute policies)
fwd_mod, bwd_mod = differentiate(Step, wrt=("x", "w_qkv", "w_o"), recompute=())
print("Saved across fwd->bwd:", saved_values(fwd_mod))

# Evaluate forward + backward on sharded or unsharded test tensors (loop-stacked
# ShardTensors slice automatically across Split axes) and compare every returned
# gradient against torch.autograd.grad on an independent PyTorch reference.
```

2. **Verify the executable `torch.autograd.Function` kernel pair**:
   - Check forward outputs `(y, aux)` against the authored `@module` via `tilefoundry check`.
   - Test the paired forward + backward GPU kernels (`TileLang` or `CuTe C++`) with nonuniform upstream cotangents, non-contiguous upstream gradients, repeated calls (catching missing zero-initialization on atomic accumulation buffers), and all differentiable inputs using [testing-fwd-bwd-kernels](../../tilelang/testing-fwd-bwd-kernels/SKILL.md) and [joint-fwd-bwd.md](../../tilelang-optimization-loop/references/joint-fwd-bwd.md).
