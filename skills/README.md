# GPU kernel-development skills

Each skill sits directly in `skills/<name>/SKILL.md`, with directory name equal
to its kebab-case `SKILL.md` `name:` field so Humanize (`hmz`) and agent CLIs
discover and select every skill consistently.

| Skill | Source | Purpose |
| --- | --- | --- |
| `tilelang-optimization-loop` | This directory | End-to-end baseline, planning, lowering, validation, benchmark, and promotion loop |
| `designing-with-tilefoundry` | This directory | Authored TileFoundry `0.0.4` HIR, opaque-kernel co-design, `autodiff --saved`, and `@runtime.module` checks |
| `cuda` | This directory | Native CUDA & CuTe / CUTLASS C++ (`sm_90a`, `sm_100a`, `sm_103a`, `sm_120a`), `%globaltimer` Perfetto tracing, and PTX 9.5 / CUDA 13.5 docs |
| `writing-tilelang-kernels` | This directory | TileLang `0.1.16` lazy PrimFunc factories, eager JIT, and kernel templates |
| `writing-tilelang-design-docs` | This directory | Reviewer-facing design docs, Mermaid diagrams, and tensor-lifetime SVGs |
| `debugging-tilelang-programs` | This directory | Runtime triage, `tvm.tirx` pass/lifetime inspection, `TL_LOWER_TRACE`, and AutoDD |
| `profiling-tilelang-programs` | This directory | `do_bench` timing backends, L2 calibration, and IKET warp timelines |
| `torch-profiling-tilelang-programs` | This directory | `torch.compile` Inductor graph/code inspection and `torch.profiler` timelines |
| `optimizing-tilelang-programs` | This directory | `T.Pipelined`, swizzles, `T.WSSchedule`, autotuning, and CuTe C++ escalation |
| `testing-fwd-bwd-kernels` | This directory | `torch.autograd.Function` mechanics, packed-varlen zero-recompilation, and backward checks |
| `KernelWiki` | Pinned external repository in `external.json` | Hopper/Blackwell hardware mechanisms and upstream kernel/PR knowledge base |

The `tilelang-cuda-skills` wheel bundles the ten local skills and `external.json`.
`tilelang-cuda-skills skills install --dest DIR` copies the ten skills into `DIR`
and materializes `KernelWiki` into `DIR/KernelWiki` at the pinned revision in
`external.json` (pass `--no-fetch` to skip external fetching).
