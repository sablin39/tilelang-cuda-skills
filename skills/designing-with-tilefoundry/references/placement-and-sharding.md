# Placement, Sharding, and Layout Translation

Reference for authoring meshes, distributed sharding, and CuTe layouts in TileFoundry HIR and translating them cleanly into TileLang or CuTe / CUTLASS C++. Read `tilefoundry spec terms`, `tilefoundry spec shard`, and `tilefoundry spec parser` for the full specification.

## Normative vocabulary (`tilefoundry spec terms`)

| Term | Meaning in HIR |
| --- | --- |
| **Unit & Topology** | Physical execution or storage granularity declared by a target (e.g., `Topology("gpu", N)` at system scale; `Topology("cta", ...)` or HBM/SMEM/TMEM/RF inside a device). |
| **Mesh & Mesh Axis** | Named multidimensional coordinate grid `Mesh(topologies, shape_or_layout, names=...)` over topology units. |
| **Placement** | Concrete coordinate tuple identifying one unit on a `Mesh`. |
| **ShardLayout** | How a logical tensor maps onto a `Mesh`: per-axis `Split(dim)`, `Broadcast()` (default when unmarked), `Varying()`, or `Partial("sum")`. |
| **Layout** | CuTe layout algebra `Layout(shape, stride)` (and `ComposedLayout` / `Swizzle`) mapping logical coordinates to 1D storage offsets. |

## Authoring meshes and distributed sharding (lexical placement sugar)

In authored `@module` code, bind the execution mesh on the `@module` class body (`mesh = MESH`) and write sharded `@func` signatures and `tf.reshard(...)` targets using **lexical placement sugar**:

- **`Split` axis**: `dim @ mesh.axis` or multi-axis `dim @ (cta.tile, m.x)`
- **`Broadcast` (default)**: leave the axis unmarked, e.g. `Tensor[(B, S, H), "bf16", "gmem"]` or `tf.reshard(k, layout=(TOKENS, WIDTH), storage="gmem")` (`B()` is never written in value states, and `@ {B()}` is rejected)
- **`Partial` / `Varying` states**: attach `@ {mesh.axis @ P("sum")}` or `@ {cta.row @ V()}` to a layout or dimension tuple (including swizzled ring buffers such as `(Layout((80, (4, 64)), (64, (5120, 1))) | Swizzle(3, 4, 3)) @ {cta.row @ V()}`, which `tf.bitcast` re-views per copy)
- **Sub-mesh unit set**: `layout @ mesh[s]` or `with Mesh(mesh[s], layout=(DP, EP, CP), names=("data", "ep", "cp")) as stage:`

```python
from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

GPUS = DP * TP
TARGET = cuda.Target("nvidia.h200_sxm", device_count=GPUS)
TOPOLOGIES = (Topology("gpu", GPUS), Topology("cta", 1))
MESH = Mesh((TOPOLOGIES[0],), (DP, TP), names=("dp", "tp"))

@module(entry="forward", target=TARGET, topologies=TOPOLOGIES)
class ShardedMLP:
    mesh = MESH

    @func
    def forward(
        x: Tensor[(B @ mesh.dp, S, H), "bf16", "gmem"],
        w_up: Tensor[(F @ mesh.tp, H), "bf16", "gmem"],   # NK layout for b_layout="NK"
        w_dn: Tensor[(H, F @ mesh.tp), "bf16", "gmem"],
    ):
        with mesh:
            h = tf.silu(tf.matmul(x, w_up, b_layout="NK"))
            # Local matmul across Split K-axis yields Partial("sum") on mesh.tp;
            # tf.reshard back to (B @ mesh.dp, S, H) inserts an explicit all_reduce on tp.
            y_partial = tf.matmul(h, w_dn, b_layout="NK")
            return tf.reshard(y_partial, layout=(B @ mesh.dp, S, H), storage="gmem")
```

- **`LexicalMeshReferenceRule`**: Every `mesh.axis` used in lexical placement sugar must resolve to a `Mesh` declared on the enclosing `@module` class body (`mesh = MESH`, which binds `mesh` in every `@func` signature and body of that class) or a `with Mesh(...) as m:` header. Referencing an external module-global `MESH.dp` directly inside an annotation or open mesh scope is refused by the parser.

### Sub-meshes and `Varying` accounting

- **Sliced sub-meshes**: Scope work to a subset of ranks (such as one pipeline stage `s` or an expert subgroup) by slicing the outer mesh: `with Mesh(mesh[s], layout=(DP, EP, CP), names=("data", "ep", "cp")) as stage:`.
- **Per-unit vs total accounting**:
  - `tilefoundry analyze --compute-cost` and `--memory` report both total executed traffic/FLOPs and per-unit shares across every declared topology (`Varying` values track per-coordinate differences accurately, and `tilefoundry autodiff --saved` reports per-device local shard bytes).
  - Pass `--topology <name>` to `tilefoundry analyze --memory --performance` when a program shards across multiple topologies and you want capacity/timing evaluated against a specific unit level.

## Programmatic `ShardLayout.from_logical` and custom sharded `Op` pitfalls

Reserve `ShardLayout.from_logical(shape, mesh, attrs, storage="gmem", owners=TARGET.storage_owners)` + `TensorType(...)` for **Python-level metaprogramming** (such as custom-`Op` `@typeinfer.register` callbacks or multi-configuration type factories) rather than hand-authored `@func` annotations, and watch two runtime/typeinfer invariants:

1. **All-`Broadcast` `ShardLayout` canonicalizes to plain `Layout(shape)`**: `ShardLayout.from_logical(shape, mesh, (Broadcast(), ...), ...)` canonicalizes to an unsharded `Layout(shape)`, so `shard_layout_of(tensor_type)` returns `None` even inside `with mesh:`. When authoring `@typeinfer.register` for a custom backward `Op` that produces `Partial("sum")` gradients for regathered `Broadcast` inputs (such as context-parallel `dk_all`/`dv_all`), recover the active `Mesh` from a `Split`-sharded sibling operand (like `q` or `do`) or an explicit mesh handle rather than assuming `shard_layout_of(k_all)` is non-`None`.
2. **`evaluator.common_placements(*holders)` returns `()` on global-view `ShardTensor`s**: during `differentiate` + `evaluator.evaluate` on regathered or loop-stacked graphs, `ShardTensor` arguments can arrive in global view (`holder.is_global == True`), making `evaluator.common_placements(*holders)` return `()`. Custom sharded `@evaluator.register` callbacks that construct `ShardTensor` outputs (for example, `Partial("sum")` cotangents scaled by `1 / len(placements)` or placed on one coordinate) must fall back to enumerating `Placement(mesh, coord)` across `mesh` (using `holder.at(placement)` for local slices) whenever `common_placements` is empty.

## Translating HIR layouts into TileLang and CuTe C++

TileFoundry's `Layout(shape, stride)` and `Swizzle` follow CuTe's layout algebra directly, so an authored HIR layout translates without re-deriving indexing math:

1. **Into [CuTe / CUTLASS C++](../../cuda/references/cute-cutlass-cpp.md)** (`include/cute/layout.hpp` via `ensure_cutlass_includes()`):
   - HIR `Layout((M, K), (K, 1))` (row-major) $\leftrightarrow$ `cute::make_layout(cute::make_shape(Int<M>{}, Int<K>{}), cute::make_stride(Int<K>{}, Int<1>{}))` (`cute::LayoutRight`).
   - Hierarchical / tiled modes `Layout(((BM, TilesM), (BK, TilesK)), ...)` map 1-to-1 to nested `cute::Shape` / `cute::Stride` tuples and `cute::composition(swizzle, smem_layout)`.
2. **Into [TileLang](../../writing-tilelang-kernels/SKILL.md)**:
   - Express tile extents via `T.alloc_shared((BM, BK), dtype)` / `T.alloc_fragment(...)` (or `T.alloc_tmem` on SM100), apply `T.annotate_layout({buf: T.Layout(...)})` or `T.make_blockscaled_gemm_layout(...)` when overriding inferred swizzles, and verify the compiler's chosen physical map with `PassConfigKey.TL_LAYOUT_VISUALIZATION_ENABLE: True` (see [compiler-tools.md](../../debugging-tilelang-programs/references/compiler-tools.md)).

## Targets and hardware facts

List and inspect bundled hardware profiles before modeling rooflines or capacities:

```bash
tilefoundry target list
tilefoundry target show nvidia.b200_sxm
tilefoundry target show nvidia.h200_sxm
tilefoundry target show nvidia.rtx_6000_ada
```

Bundled target families cover `cpu.Target`, NVIDIA `cuda.Target` (`b200_sxm`, `h200_sxm`, `rtx_6000_ada`), and Apple `amx.Target`, `ane.Target`, and `metal.Target`. Always pass the exact SKU matching the deployment GPU so `ideal-ns`, `bound-by`, and memory-capacity checks use the right bandwidth, tensor-core throughput, and on-chip SRAM limits.
