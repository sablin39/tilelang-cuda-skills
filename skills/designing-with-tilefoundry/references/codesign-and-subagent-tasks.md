# Co-Design, Iterative Opaque-Kernel Swapping, and Subagent Tasking

Concrete patterns for modeling composite blocks and distributed training/inference steps in TileFoundry HIR, co-designing fusion, saved state, and collective overlap, and delegating kernel replacements to subagents.

## 1. Opaque kernel `@module` + `@autodiff.register(Module)`

Represent any atomic kernel boundary (PyTorch baseline op, external FlashAttention/cuBLAS kernel, or swapped TileLang/CuTe C++ kernel) as leaf `Op`(s) in the `tf` dialect wrapped by a child `@module` carrying a module-level reverse-mode rule:

```python
import dataclasses
import isl
import torch
from tilefoundry.dsl import *
from tilefoundry.interfaces import access, autodiff, cost, evaluator, typeinfer
from tilefoundry.ir import expr, pattern
from tilefoundry.passes.transforms.differentiate import saved_values
from tilefoundry_nvidia import cuda

TARGET = cuda.Target("nvidia.h200_sxm", device_count=4)
TOPOLOGIES = (Topology("gpu", 4), Topology("cta", 1))

# 1. Leaf forward & backward Ops (no Op-level autodiff rule needed inside a rule-bearing Module)
@expr.register_op(dialect="tf", category="custom", name="flash_attention")
class FlashAttentionOp(expr.Op):
    q = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())
    k = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())
    v = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())

@expr.register_op(dialect="tf", category="custom", name="flash_attention_bwd")
class FlashAttentionBwdOp(expr.Op):
    do = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())
    q = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())
    k = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())
    v = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())
    lse = expr.ParamDef(kind="input", pattern=pattern.is_ranked_tensor())

# Register @typeinfer.register, access.register_relation (isl.map), @cost.register,
# and @evaluator.register on both leaf Ops so `analyze` and `evaluator.evaluate`
# work before any GPU twin exists.

def build_flash_attention(QType, KVAllType, axes=("cp",), sizes=(4,)):
    @module(entry="forward", target=TARGET, topologies=TOPOLOGIES)
    class FlashAttention:
        mesh = Mesh(("gpu",), sizes, names=axes)

        @func
        def forward(q: QType, k: KVAllType, v: KVAllType):
            with mesh:
                # Returns compact auxiliary state (o, lse) instead of T_q x T_kv scores.
                return tf.flash_attention(q, k, v)

    # Key rules for @autodiff.register(Module):
    # - Registration keys on the live Module value: apply AFTER any dataclasses.replace(...).
    # - Guard factory functions so repeated calls producing equal Modules do not double-register.
    FlashAttention = dataclasses.replace(FlashAttention, name="FlashAttention")
    if not autodiff.registry.has(FlashAttention):
        @autodiff.register(FlashAttention)
        def _(call: expr.Call, cotangent, ctx: autodiff.Context) -> tuple:
            q, k, v = call.args
            if cotangent[0] is None:
                return (None, None, None)
            # Only projects index 1 (`lse`); index 0 (`o`) is NOT saved unless read here!
            lse = ctx.call("tuple_get_item", call, ctx.constant(1))
            grads = ctx.call("flash_attention_bwd", cotangent[0], q, k, v, lse)
            return tuple(ctx.call("tuple_get_item", grads, ctx.constant(i)) for i in range(3))

    return FlashAttention
```

### Critical saved-state invariants

- **Programmatic `saved_values(fwd_mod)` structure**: `differentiate(Mod, wrt=..., recompute=...)` returns `(fwd_mod, bwd_mod)`, and `saved_values(fwd_mod)` returns `tuple[Saved, ...]` where each `Saved` has `(name: str, type: types.Type, origin: str, buffer: Saved | None, parameter: bool)`. Entries with `s.parameter == True` are entry-function inputs/weights held anyway (not newly allocated forward-to-backward activations), and entries with `s.buffer is not None` are aliased views keeping `s.buffer` alive; filter `not s.parameter` and deduplicate root buffers `(s.buffer or s)` when summing saved activation byte totals.
- **Per-field tuple saving**: `differentiate` saves and loop-stacks **only** the constant-index `tuple_get_item` projections actually read by backward (`<name>[<i>]`). Above, `cotangent` is a Python `(do, dlse)` tuple and the rule projects only `call` index `1` (`lse`), so `o` is never duplicated in saved state (and for `topk` returning `(values, indices)`, reading only `indices` drops `values` automatically).
- **Atomic boundary under `--recompute`**: `differentiate` treats a `@autodiff.register(Module)` child as an atomic black box. Recompute selectors may recompute inputs feeding the module (such as regathered `k_all`/`v_all`) or an enclosing transparent block, but selectors targeting variables *inside* the rule-bearing module are refused.
- **Trained weights vs `ConstTensor`**: Declare differentiable parameters passed to `--wrt` / `differentiate(..., wrt=...)` as ordinary `Tensor` / `TensorType` parameters (`ConstTensor` is strictly for frozen constants/inference weights without gradients).
- **Source round-tripping**: Reparsing printed HIR text constructs a new `Module` instance without Python-attached `@autodiff.register` rules unless re-registered in Python.
- **Custom sharded `Op` & `tilefoundry check` pitfalls**: Remember that all-`Broadcast` `ShardLayout.from_logical` canonicalizes to plain `Layout` (`shard_layout_of(...) is None`), `evaluator.common_placements(*holders)` returns `()` on global-view `ShardTensor`s (see [placement-and-sharding.md](placement-and-sharding.md)), and multi-unit sharded steps need an all-`Broadcast` `CheckStep` wrapper plus `--json` for `tilefoundry check` (see [tilelang-twin.md](tilelang-twin.md)).

## 2. Transparent composite `@module`s for explicit collectives and comm-comp overlap

Never bury cross-rank collectives (`all_gather`, `reduce_scatter`, `all_reduce`, `all_to_all`, P2P `send`/`recv`) inside an opaque compute `Op`. Keep collectives as explicit `tf.reshard(...)` transitions (`Reshard` edges) in an outer transparent `@module`:

```python
@module(entry="forward", target=TARGET, topologies=TOPOLOGIES)
class CPAttention:
    mesh = Mesh(("gpu",), (CP,), names=("cp",))
    attention = build_flash_attention(Q, KVall, axes=("cp",), sizes=(CP,))

    @func
    def forward(q: Q, k: KVt, v: KVt):
        with mesh:
            # Explicit Reshard: Split(1) -> Broadcast() on "cp" (all_gather)
            k_all = tf.reshard(k, layout=KVall.layout, storage="gmem")
            v_all = tf.reshard(v, layout=KVall.layout, storage="gmem")
            # Local rule-bearing kernel runs on local Q shard against gathered K/V;
            # its backward emits Partial("sum") on dk_all/dv_all, which outer Reshard
            # back to KVt.layout (Split(1)) lowers into reduce_scatter.
            o, _ = attention(q, k_all, v_all)
            return o
```

### Co-design checklist across the three axes

| Co-design axis | HIR inspection command / pass | High-leverage structural moves |
| --- | --- | --- |
| **Fusion boundaries** | `tilefoundry analyze model.py:Step out.txt --compute-cost --memory --roofline --performance` | Pack sibling GEMMs sharing an activation read (`[Q, K, V, Gate, Beta]`); fuse pre-norm/RoPE/quantize or activation/unpermute epilogues; split cleanly at `Reshard` boundaries (`ep > 1` `Router -> [all_to_all] -> Experts -> [all_to_all] -> Combine` vs fused `ep == 1`) and before register/SMEM cliffs. |
| **Forward-backward saved state** | `tilefoundry autodiff model.py:Step --wrt ... --saved` (`saved_values(fwd)`) | Return compact `(y, aux)` (`lse`, chunk boundary state `h0`, `i64` top-k indices, quantized/`bf16` router weights instead of `fp32` temporaries). Compare `--recompute` selectors: regather-only (`CPAttention:k_all`, `CPAttention:v_all`), whole-block (`Layer`), or per-slot override (`Step.layers.0:None`). |
| **Comm-comp overlap** | Inspect data-dependency chains across `Reshard` edges in authored/differentiated HIR | Keep sibling compute (`SharedExpert`, independent projections) off `all_to_all` / `all_gather` dependency chains; prefetch next-layer FSDP weight `all_gather` and overlap previous-layer `Partial("sum") -> Split` `reduce_scatter` on a dedicated communication stream synchronized via CUDA events. |

For multi-layer `for i in range(L):` loops over a sharded `ModuleList`, `differentiate` stacks per-layer saved values along a leading layer dimension and `evaluator.evaluate` slices `ShardTensor`s across `Split` axes automatically (`eval_slice`), allowing end-to-end gradient parity checks against `torch.autograd.grad`.

## 3. Agent-as-glue backend routing & iterative swap loop

TileFoundry models semantics and costs; the agent lowers each selected opaque `@module` into executable GPU code:

| Boundary characteristics | Recommended lowering glue | Profiling & verification tools |
| --- | --- | --- |
| Tiled GEMM, fused epilogue/prologue, chunked scan/attention, block-scaled MMA, standard pipelines | **[TileLang](../../tilelang/writing-tilelang-kernels/SKILL.md)** (`@tilelang.jit`, `T.Pipelined`, `T.WSSchedule`) | `do_bench`, [IKET warp traces](../../tilelang/profiling-tilelang-programs/references/iket-profiling.md), `@runtime.module` + `tilefoundry check` |
| Custom CuTe layout algebra, bespoke warp-specialized `mbarrier`/`tcgen05`/TMEM/CLC/PDL protocols, ragged MoE TMA descriptors, inline PTX, or multi-stream event glue | **[Pinned CuTe / CUTLASS C++](../../cuda_skill/references/cute-cutlass-cpp.md)** (`external/TileFoundry/third_party/cutlass/include`, optionally seeded from TileLang `kernel.get_kernel_source()`) | [`%globaltimer` Perfetto traces](../../cuda_skill/references/profiling-and-globaltimer.md), `ncu -lineinfo`, `compute-sanitizer`, `@runtime.module` + `tilefoundry check` |

### Iterative swap loop

1. **Baseline**: Start with 100% opaque baseline `@module`s (calibrated with measured PyTorch/vendor timings in `@cost.register` or roofline defaults).
2. **Rank**: Identify the top step-time + saved-memory lever from `analyze` and `autodiff --saved`.
3. **Propose boundary**: Adjust the HIR cut (e.g., merge norm + packed projection, shrink `(y, aux)` saved tuple, or split out an independent branch to overlap `Reshard`) and verify the HIR transformation preserves `evaluator.evaluate` parity.
4. **Implement & gate**: Swap the target opaque `@module`(s) into TileLang or pinned CuTe C++, verify forward + backward equivalence, and benchmark on hardware.
5. **Re-calibrate**: Plug measured latency and updated saved-state bytes back into the composite HIR model, verify end-to-end step peak memory and stream overlap (`nsys` / `torch.profiler`), and pick the next opaque boundary.

## 4. Deriving and assigning subagent tasks

Slice parallel subagent work along explicit `@module` and `Reshard` boundaries so lanes never edit the same kernel files or share hidden mutable state (for example, in a hybrid recurrence/attention + MoE layer: **Lane 1** pre-norm + packed projection + short conv; **Lane 2** core recurrence/attention fwd+bwd with compact `(o, aux)` state; **Lane 3** router saved-state compression + expert MLP; **Lane 4** dual-stream overlap of `SharedExpert` with `EP AllToAll`).

### Unbiased subagent packet template

Give each worker **hard boundary contracts and physical budgets**, never unverified tile/stage/warp guesses:

```markdown
## Task Packet: <ModuleName> Replacement

- **Boundary signature**:
  - Inputs: <names, shapes, dtypes, strides/layouts, Split/Broadcast/Partial ownership>
  - Outputs: <forward tuple (y, aux), exact shapes/dtypes>
  - Saved-state budget: <exact tensors allowed across fwd->bwd; max bytes/token>
- **Communication invariant** (if adjacent to collectives):
  - Keep cross-rank collectives external; emit <Partial("sum") / local shard> as specified.
- **Allowed files**: `<kernels/lane_x/...>` (do not modify coordinator HIR or other lanes).
- **Target & backend options**: `<GPU SKU, SM arch>`; implement in TileLang (`writing-tilelang-kernels`, `tilelang-optimization-loop`) or pinned CuTe C++ (`cuda`, `-I<suite>/external/TileFoundry/third_party/cutlass/include`). Consult `KernelWiki` for hardware mechanisms.
- **Reference oracle & promotion gates**:
  1. Standalone forward + backward parity (`tilefoundry check` predicates / `torch.autograd.grad` tolerances across main + tail shapes and repeated calls).
  2. Warmed latency benchmark vs baseline (`do_bench` / CUDA events) + lowering and profiler evidence (IKET or `%globaltimer` / `ncu`).
- **Required return**: source files, exact commands run, correctness log, baseline-vs-candidate latency table, and a [stage report](../../tilelang-optimization-loop/references/stage-handoff.md).
```
