---
name: writing-tilelang-design-docs
description: Write human-facing TileLang design documents for proposed or completed kernel implementations. Use when explaining an algorithm, execution mapping, memory flow, pipeline, tensor lifetimes, compiler evidence, tradeoffs, validation, or measured results to a reviewer. For machine-checked HIR modeling and static cost analysis use designing-with-tilefoundry.
---

# Writing TileLang Design Documents

Write a technical design document that a human reviewer can evaluate without
reading kernel source first: problem contract, chosen execution and memory
mapping, synchronization protocol, tradeoffs, and supporting compiler or runtime
evidence. Keep operational scratch files (task checklists, raw CSVs, trial logs)
outside the narrative and link only curated artifacts.

## Establish the document state

Declare four header fields at the top of every document:

- **Status:** `Proposed` | `In implementation` | `Implemented` | `Validated`
- **Scope:** mathematical operation, shapes, dtypes, strides, fwd/bwd coverage, and exclusions
- **Target:** GPU architecture (`sm_90a`, `sm_100a`, etc.) and implementation stack (TileLang backend or escalated CuTe / CUTLASS C++)
- **Evidence state:** specialization and workload under which compiler and runtime figures were captured

Use future tense for proposed behavior and past/present tense for observed
lowering or measurements. When updating a proposal after implementation, replace
predictions with observed figures and retain only alternatives that still explain
the shipped design.

## Structure and format selection

Lead with a 2–3 paragraph overview stating the bottleneck or requirement, the
core tiling/pipelining idea, and the expected or measured result. Walk from
mathematical semantics to grid/CTA/warpgroup partition, memory hierarchy
movement, compute/pipeline stages, and host integration.

Tag every figure and claim with one of four evidence levels and state the exact
specialization it represents:

- **`conceptual`:** intended dataflow, tile ownership, or stage protocol.
- **`authored-model`:** machine-checked static design model (e.g. TileFoundry HIR graph and static roofline report).
- **`compiler-derived`:** specialized TIR, lowered CUDA/PTX/SASS, layout plot, or allocator/lifetime span from an emitted artifact.
- **`runtime-measured`:** GPU event/CUPTI latency, `%globaltimer` phase cycles, or Nsight / Perfetto timeline on real hardware.

Choose the output format that matches the review task:

- **Markdown ([design-doc-template.md](references/design-doc-template.md)):**
  default for PRs, proposals, and implementation reports in version control.
- **Offline interactive HTML ([interactive-design-doc-template.html](references/interactive-design-doc-template.html)):**
  use when reviewers benefit from filtering `conceptual`, `authored-model`,
  `compiler-derived`, and `runtime-measured` cards (`data-evidence="..."`) or
  collapsing large lowering/trace views. Keep HTML self-contained (export Mermaid
  to local SVG when offline; keep conclusions visible in main prose without JS).

## Choose visuals by review question

| Review question | Visual | Source evidence |
| --- | --- | --- |
| What does the operator compute and fuse? | Operation & fusion-boundary diagram | Reference and kernel source |
| Which placement/sharding split was modeled? | TileFoundry HIR export + static cost table | Authored HIR module, target, and dimension bindings ([designing-with-tilefoundry](../../designing-with-tilefoundry/SKILL.md)) |
| How is work partitioned across hardware? | Grid -> CTAcluster/CTA -> warpgroup/warp -> lane map | Specialized TIR (`get_tir`) or CuTe `TiledMMA` / CTA layout |
| Where does each tensor reside and move? | Global -> SRAM (`shared.dyn`) -> TMEM (`shared.tmem`) / Fragment (`local.fragment`) diagram | Specialized TIR and `get_kernel_source()` / CuTe C++ |
| How do producer and consumer stages synchronize? | Stage/mbarrier sequence diagram | `T.Pipelined` / `T.WSSchedule` lowering or explicit `mbarrier` protocol |
| Which thread owns each logical tile element? | Layout SVG (`tilelang.tools.plot_layout`) or CuTe layout print | Inferred/annotated `Fragment` or CuTe `Layout` |
| How do buffers share SRAM / TMEM over time? | Tensor-lifetime SVG (`render_tensor_lifetimes.py`) | Lowered IR boundary + allocator offsets ([buffer-lifetime-analysis.md](../debugging-tilelang-programs/references/buffer-lifetime-analysis.md)) |
| Which compiler pass changed the loop or copy? | IR Lower Trace or Pass Visualizer excerpt | `TL_LOWER_TRACE` HTML or `nvcc -ptx` / `cuobjdump -sass` |
| What actually overlaps on the GPU? | Cropped Perfetto / Nsight timeline or `%globaltimer` phase chart | Captured trace or device cycle counters |

Never mix static cost estimates, compiler statement indices, and wall-clock GPU
timestamps on the same axis.

When a design begins from a TileFoundry model, follow
[designing-with-tilefoundry](../../designing-with-tilefoundry/SKILL.md)
([codesign-and-subagent-tasks.md](../../designing-with-tilefoundry/references/codesign-and-subagent-tasks.md)
and [placement-and-sharding.md](../../designing-with-tilefoundry/references/placement-and-sharding.md)):
include a static DOT/SVG export, the static cost/roofline summary, and the exact
`tilefoundry` CLI selector rather than linking only the live HIR viewer (which
depends on a local server and browser cache). Pair that `authored-model` figure
with a `compiler-derived` TIR or CuTe C++ figure ([tilelang-twin.md](../../designing-with-tilefoundry/references/tilelang-twin.md))
to demonstrate whether the lowered kernel realized the modeled placement.

## Mermaid patterns for memory flow and pipelines

Adapt node labels to actual buffer names, tile extents, dtypes, and TIR scopes:

```mermaid
flowchart LR
    A["A · global<br/>M×K · fp16"] --> AS["A_shared · shared.dyn<br/>BM×BK×stages"]
    B["B · global<br/>N×K · fp16"] --> BS["B_shared · shared.dyn<br/>BN×BK×stages"]
    AS --> MMA["T.gemm / tcgen05"]
    BS --> MMA
    MMA --> CT["C_tmem · shared.tmem<br/>BM×BN · fp32"]
    CT --> CF["C_frag · local.fragment<br/>epilogue cast"]
    CF --> C["C · global<br/>M×N · fp16"]
```

Use solid arrows for data movement and dashed arrows (`-.->`) for barrier
arrivals/waits. For multi-stage or warp-specialized loops, show buffer versions
and barrier handoffs without treating vertical spacing as measured duration:

```mermaid
sequenceDiagram
    participant G as Global DRAM
    participant S as shared.dyn [stage s]
    participant M as MMA / shared.tmem
    participant E as Epilogue warps
    G->>S: TMA load (mbarrier expect_tx)
    S->>M: consumer_wait(smem) -> MMA issue
    M-->>S: consumer_release(smem)
    M->>E: producer_commit(tmem) -> TMEM->fragment->global
```

## Collect compiler and runtime evidence (TileLang and CuTe C++)

- **TileLang lowering and layouts:** use `tilelang.tools.plot_layout`, IR Lower
  Trace (`TL_LOWER_TRACE`), Pass Visualizer, and `compile_only` as documented in
  [compiler-tools.md](../debugging-tilelang-programs/references/compiler-tools.md).
- **Escalated CuTe / CUTLASS C++ kernels:** cite the generated PTX/SASS
  (`cuobjdump --dump-sass`), `ptxas -v` register/SMEM/spill counts, and warpgroup
  `mbarrier`/`tcgen05` structure from
  [cute-cutlass-cpp.md](../../cuda_skill/references/cute-cutlass-cpp.md).
- **Buffer lifetimes across TIR and Blackwell scopes:** extract reviewed access
  or allocator-live intervals per
  [buffer-lifetime-analysis.md](../debugging-tilelang-programs/references/buffer-lifetime-analysis.md)
  and render them to standalone SVG using the schema in
  [tensor-lifetime-format.md](references/tensor-lifetime-format.md) (supports
  `global`, `shared`, `shared.dyn`, `shared.barrier`, `tmem`, `shared.tmem`,
  `fragment`, `local.fragment`, `local.reducer`, `local`, and `local.var`):

```bash
python3 <design-doc-skill>/scripts/render_tensor_lifetimes.py \
  lifetimes.json --output smem-lifetimes.svg
```

- **Runtime timelines and intra-kernel phase timing:** capture operator-level
  timelines with [torch-profiling-tilelang-programs](../torch-profiling-tilelang-programs/SKILL.md)
  or [iket-profiling.md](../profiling-tilelang-programs/references/iket-profiling.md),
  and capture Nsight Systems / Nsight Compute metrics or low-overhead device
  `%globaltimer` phase traces (for both CuTe C++ and lowered CUDA kernels) via
  [profiling-and-globaltimer.md](../../cuda_skill/references/profiling-and-globaltimer.md).

Store SVG diagrams, JSON lifetime inputs, and cropped trace screenshots beside
the document with descriptive relative paths (`memory-flow.svg`,
`smem-lifetimes.svg`, `globaltimer-phases.svg`). Ask before installing optional
plotting packages such as `matplotlib`.

When participating in [tilelang-optimization-loop](../../tilelang-optimization-loop/SKILL.md), return a bounded stage report following [stage-handoff.md](../../tilelang-optimization-loop/references/stage-handoff.md).
