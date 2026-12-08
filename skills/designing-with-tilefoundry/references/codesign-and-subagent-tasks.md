# Co-Design, Iterative Opaque-Kernel Swapping, and Subagent Tasking

Concrete patterns for modeling composite blocks and distributed training/inference steps in TileFoundry HIR, co-designing fusion, saved state, and collective overlap, and delegating kernel replacements to subagents. Run `tilefoundry tutorial training` and `tilefoundry tutorial optimize` to inspect the installed end-to-end walkthroughs.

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

GPUS = 4
TARGET = cuda.Target("nvidia.h200_sxm", device_count=GPUS)
TOPOLOGIES = (Topology("gpu", GPUS), Topology("cta", 1))
MESH = Mesh((TOPOLOGIES[0],), (GPUS,), names=("cp",))

# 1. Leaf forward & backward Ops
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

@module(entry="forward", target=TARGET, topologies=TOPOLOGIES)
class FlashAttention:
    mesh = MESH

    @func
    def forward(
        q: Tensor[(TOKENS @ mesh.cp, WIDTH), "bf16", "gmem"],
        k: Tensor[(TOKENS, WIDTH), "bf16", "gmem"],
        v: Tensor[(TOKENS, WIDTH), "bf16", "gmem"],
    ):
        with mesh:
            # Returns compact auxiliary state (o, lse) instead of T_q x T_kv scores.
            return tf.flash_attention(q, k, v)

# Key rules for @autodiff.register(Module):
# - Registration keys on the live Module value: apply AFTER any dataclasses.replace(...).
# - Guard factory functions with `if not autodiff.registry.has(Mod):` so equal Modules do not double-register.
@autodiff.register(FlashAttention)
def _(call: expr.Call, cotangent, ctx: autodiff.Context) -> tuple:
    q, k, v = call.args
    if cotangent[0] is None:
        return (None, None, None)
    # Only projects index 1 (`lse`); index 0 (`o`) is NOT saved unless read here!
    lse = ctx.call("tuple_get_item", call, ctx.constant(1))
    grads = ctx.call("flash_attention_bwd", cotangent[0], q, k, v, lse)
    return tuple(ctx.call("tuple_get_item", grads, ctx.constant(i)) for i in range(3))
```

### Critical saved-state and `differentiate` invariants

- **`--saved` CLI table (`held` vs `parameters`, per-GPU shard bytes)**: `tilefoundry autodiff --wrt q,k,v --saved model.py:Mod` prints each saved value's local per-device `bytes` (one GPU's shard for `Split` tensors) and finishes with two totals: **`held`** (newly retained forward activations that cost training memory) and **`parameters`** (entry parameters already held by the caller at zero copy cost). For programmatic accounting, `saved_values(fwd_mod)` returns `tuple[Saved, ...]` with `(name, type, origin, buffer, parameter)`; filter `not s.parameter` and deduplicate root buffers `(s.buffer or s)`.
- **Explicit `Step` `@module` for combined `fwd + bwd` analysis**: `Fwd, Bwd = differentiate(Mod, wrt=...)` builds no loss and no step. To price combined forward + backward FLOPs, traffic, or peak memory with `tilefoundry analyze`, author a `Step` `@module` with `forward, backward = Fwd, Bwd` whose entry runs `out, saved = forward(...); return out, backward(dy, saved)`.
- **Why `@autodiff.register(Module)` beats `@autodiff.register(Op)`**: Both `Op` and `Module` accept `@autodiff.register(...)`. Attaching the rule to the child `Module` seals it against `--recompute`: a selector naming the rule-bearing `Module` (or an interior variable) is refused, and a selector naming an enclosing block will not re-run the forward kernel during backward just to regenerate `lse`. Because `differentiate` takes custom rules as given without verifying gradient math, always pair them with `@evaluator.register` + `torch.autograd.grad` parity and `tilefoundry check`.
- **Per-field tuple saving**: `differentiate` saves and loop-stacks **only** the constant-index `tuple_get_item` projections actually read by backward (`<name>[<i>]`). Above, `cotangent` is `(do, dlse)` and the rule projects only `call` index `1` (`lse`), so `o` is never duplicated in `held`.
- **`ModuleList` per-slot `--recompute` cutting rules**: Differentiating a `for i in range(L):` loop over `layers = ModuleList(Block, L)` stacks per-layer saved values along a leading layer axis (`Split(a)` becomes `Split(a + 1)`). Passing a per-element selector such as `--recompute Step.layers.0:None` or `--recompute Stack.layers.1` cuts the `ModuleList` and loop into consecutive runs (`layers_0`, `layers_1`, ...), which **refuses subtrees containing `ConstTensor` parameters** (because cutting would move the weight's resource path) and refuses loop-body values read by backward in `Partial` state. Declare trained weights passed to `--wrt` as ordinary `Tensor` parameters (`ConstTensor` is strictly for frozen inference constants).
- **Source round-tripping**: Reparsing printed HIR text constructs a new `Module` instance without Python-attached `@autodiff.register` rules unless re-registered in Python.
- **Custom sharded `Op` & `tilefoundry check` pitfalls**: Remember that all-`Broadcast` `ShardLayout.from_logical` canonicalizes to plain `Layout` (`shard_layout_of(...) is None`), `evaluator.common_placements(*holders)` returns `()` on global-view `ShardTensor`s (see [placement-and-sharding.md](placement-and-sharding.md)), and multi-unit sharded steps need an all-`Broadcast` `CheckStep` wrapper plus `--json` for `tilefoundry check` (see [tilelang-twin.md](tilelang-twin.md)).

## 2. Transparent composite `@module`s for explicit collectives and comm-comp overlap

Never bury cross-rank collectives (`all_gather`, `reduce_scatter`, `all_reduce`, `all_to_all`, P2P `send`/`recv`) inside an opaque compute `Op`. Keep collectives as explicit `tf.reshard(...)` transitions (`Reshard` edges) in an outer transparent `@module`:

```python
@module(entry="forward", target=TARGET, topologies=TOPOLOGIES)
class CPAttention:
    mesh = MESH
    attention = FlashAttention

    @func
    def forward(
        q: Tensor[(TOKENS @ mesh.cp, WIDTH), "bf16", "gmem"],
        k: Tensor[(TOKENS @ mesh.cp, WIDTH), "bf16", "gmem"],
        v: Tensor[(TOKENS @ mesh.cp, WIDTH), "bf16", "gmem"],
    ):
        with mesh:
            # Explicit Reshard: Split(0) -> unmarked Broadcast on mesh.cp (all_gather)
            k_all = tf.reshard(k, layout=(TOKENS, WIDTH), storage="gmem")
            v_all = tf.reshard(v, layout=(TOKENS, WIDTH), storage="gmem")
            # Local rule-bearing kernel runs on local Q shard against gathered K/V;
            # its backward emits Partial("sum") on dk_all/dv_all, and differentiate
            # automatically lowers the reverse of the forward gathers into reduce_scatters.
            o, _ = attention(q, k_all, v_all)
            return o
```

### Co-design checklist across the three axes

| Co-design axis | HIR inspection command / pass | High-leverage structural moves |
| --- | --- | --- |
| **Fusion boundaries** | `tilefoundry analyze model.py:Step out.txt --compute-cost --memory --roofline --performance` | Pack sibling GEMMs sharing an activation read (`[Q, K, V, Gate, Beta]`); fuse pre-norm/RoPE/quantize or activation/unpermute epilogues; split cleanly at `Reshard` boundaries (`ep > 1` `Router -> [all_to_all] -> Experts -> [all_to_all] -> Combine` vs fused `ep == 1`) and before register/SMEM cliffs. |
| **Forward-backward saved state** | `tilefoundry autodiff --wrt ... --saved model.py:Mod` (`held` total / `saved_values(fwd)`) | Return compact `(y, aux)` (`lse`, chunk boundary state `h0`, `i64` top-k indices, quantized/`bf16` router weights instead of `fp32` temporaries); recompute cheap elementwise activations when backward already reloads their inputs. Compare `--recompute` selectors: regather-only (`CPAttention:k_all`, `CPAttention:v_all`), whole-block (`Layer`), or per-slot override (`Step.layers.0:None`). |
| **Comm-comp overlap** | Inspect data-dependency chains across `Reshard` edges in authored/differentiated HIR | Keep sibling compute (`SharedExpert`, independent projections) off `all_to_all` / `all_gather` dependency chains; prefetch next-layer FSDP weight `all_gather` and overlap previous-layer `Partial("sum") -> Split` `reduce_scatter` on a dedicated communication stream synchronized via CUDA events. |

For multi-layer `for i in range(L):` loops over a sharded `ModuleList`, `evaluator.evaluate` slices stacked `ShardTensor`s across `Split` axes automatically (`eval_slice`), allowing end-to-end gradient parity checks against `torch.autograd.grad`.

## 3. Agent-as-glue backend routing & iterative swap loop

TileFoundry models semantics and costs; the agent lowers each selected opaque `@module` into executable GPU code:

| Boundary characteristics | Recommended lowering glue | Profiling & verification tools |
| --- | --- | --- |
| Tiled GEMM, fused epilogue/prologue, chunked scan/attention, block-scaled MMA, standard pipelines | **[TileLang](../../writing-tilelang-kernels/SKILL.md)** (`@tilelang.jit`, `T.Pipelined`, `T.WSSchedule`) | `do_bench`, [IKET warp traces](../../profiling-tilelang-programs/references/iket-profiling.md), `@runtime.module` + `tilefoundry check --json` |
| Custom CuTe layout algebra, bespoke warp-specialized `mbarrier`/`tcgen05`/TMEM/CLC/PDL protocols, ragged MoE TMA descriptors, inline PTX, or multi-stream event glue | **[CuTe / CUTLASS C++](../../cuda/references/cute-cutlass-cpp.md)** (stable `NVIDIA/cutlass` headers via `ensure_cutlass_includes()`, optionally seeded from TileLang `kernel.get_kernel_source()`) | [`%globaltimer` Perfetto traces](../../cuda/references/profiling-and-globaltimer.md), `ncu -lineinfo`, `compute-sanitizer`, `@runtime.module` + `tilefoundry check --json` |

### Iterative swap loop

1. **Baseline**: Start with 100% opaque baseline `@module`s (calibrated with measured PyTorch/vendor timings in `@cost.register` or roofline defaults).
2. **Rank**: Identify the top step-time + `held` saved-memory lever from `analyze` and `autodiff --saved`.
3. **Propose boundary**: Adjust the HIR cut (e.g., merge norm + packed projection, shrink `(y, aux)` saved tuple, or split out an independent branch to overlap `Reshard`) and verify the HIR transformation preserves `evaluator.evaluate` parity.
4. **Implement & gate**: Swap the target opaque `@module`(s) into TileLang or CuTe C++, verify forward + backward equivalence, and benchmark on hardware.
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
  - Saved-state budget: <exact tensors allowed across fwd->bwd; max held bytes/token>
- **Communication invariant** (if adjacent to collectives):
  - Keep cross-rank collectives external; emit <Partial("sum") / local shard> as specified.
- **Allowed files**: `<kernels/lane_x/...>` (do not modify coordinator HIR or other lanes).
- **Target & backend options**: `<GPU SKU, SM arch>`; implement in TileLang (`writing-tilelang-kernels`, `tilelang-optimization-loop`) or CuTe / CUTLASS C++ (`cuda`, resolving stable CUTLASS headers via `ensure_cutlass_includes()` / `CUTLASS_ROOT`). Consult `KernelWiki` for hardware mechanisms.
- **Reference oracle & promotion gates**:
  1. Standalone forward + backward parity (`tilefoundry check --json` predicates / `torch.autograd.grad` tolerances across main + tail shapes and repeated calls).
  2. Warmed latency benchmark vs baseline (`do_bench` / CUDA events) + lowering and profiler evidence (IKET or `%globaltimer` / `ncu`).
- **Required return**: source files, exact commands run, correctness log, baseline-vs-candidate latency table, and a [stage report](../../tilelang-optimization-loop/references/stage-handoff.md).
```
