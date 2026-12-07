# Tensor Constraints and Bounded Candidate Pruning

Prune large tile, stage, and warp search spaces **before** spending GPU benchmark budget by separating **hard legality** from **heuristic cost ranking**. Pair with [cost-model.md](cost-model.md) when ranking surviving candidates.

## Available solvers in the suite environment

| Tool | Best suited for |
| --- | --- |
| **Python finite enumeration** | Direct filtering over bounded `(block_M, block_N, block_K, threads, num_stages)` grids (prefer first whenever the domain is $< 10^4$ points!) |
| **TileLang `z3-solver`** (`import z3`) | Exact integer/bit-vector layout injectivity, bank-conflict periodicity, and aliasing counterexample queries |
| **TileFoundry `isl-python`** (`import isl`) | Affine/Presburger access relations, tile footprint volumes, and dependence maps |
| **TileFoundry OR-Tools CP-SAT** | Bounded integer buffer packing and discrete resource assignment (note: CP-SAT integer division truncates toward zero) |
| **TileLang `AutoTuner` / `par_compile`** | Parallel compilation (`executor="process"` or `"thread"`) and GPU timing of surviving legal configurations |

## Four-tier candidate classification

Never silently drop a configuration without recording *why*:

1. **Proven infeasible (hard reject)**: Violates an exact hardware or template contract — e.g., mandatory shared memory exceeds device opt-in limit (`cudaDevAttrMaxSharedMemoryPerBlockOptin`), unsupported MMA atom shape/alignment (`wgmma` / `tcgen05` K-tile multiple), thread count outside warpgroup multiple (`128`), or unmasked template applied to non-divisible dimensions. *(Low estimated occupancy is NOT infeasibility; compile to obtain real PTXAS register counts before rejecting on registers.)*
2. **Dominated by a sound bound (hard reject)**: Even `max(FLOPs / Peak_Compute, Mandatory_Bytes / Peak_BW)` exceeds the current measured best candidate's latency.
3. **Deferred by cost model (soft defer)**: Legal, but ranked lower by a fitted cost heuristic; retain in an exploration pool and reopen if top predictions underperform.
4. **Unresolved**: Solver timeout (`z3.unknown`) or unmodeled dynamic effect; keep eligible rather than treating `unknown` as infeasible.

## Example: Z3 counterexample query for layout aliasing

Prove injectivity or bank-conflict freedom on a bounded tile map by asking Z3 for a colliding witness (`unsat` = collision-free on that domain; `sat` = concrete colliding indices):

```python
import z3

i, j, p, q = z3.Ints("i j p q")
s = z3.Solver()
s.set(timeout=5000)
s.add(*[z3.And(0 <= v, v < 16) for v in (i, j, p, q)])

def placement(row, col):
    return row / 4, col / 4, (row % 4) * 4 + col % 4  # (tile_r, tile_c, local_offset)

s.add(z3.Or(i != p, j != q))
s.add(*[a == b for a, b in zip(placement(i, j), placement(p, q))])
print(s.check())  # unsat -> injective
```

For sub-byte types (`fp4` / `e2m1`, `fp6`), model bit offsets rather than rounding elements to bytes.

## Three-stage funnel for large searches

1. **Pre-compile filter (CPU, milliseconds)**: Enumerate finite tile/stage tuples and reject **proven infeasible** points (SMEM capacity, MMA/TMA alignment, thread/warpgroup divisibility). Strip custom metadata keys before forwarding config dicts to the kernel factory (only kernel args and `"pass_configs"` are accepted by `AutoTuner`).
2. **Compile & resource screen (`par_compile`, CPU)**: Compile top diverse survivors in parallel (`tilelang.par_compile(..., executor="process")` or `-Xptxas -v`), discard configurations with severe local-memory register spills, and refine wave/occupancy estimates from actual compiled `registers_per_thread` and `shared_mem_bytes`.
3. **Validate & benchmark (GPU)**: Run numerical validation and `do_bench` on the top ranked + structurally diverse survivors, recording outcomes in [stage-handoff.md](stage-handoff.md).
