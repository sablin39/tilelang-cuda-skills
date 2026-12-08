# GPU Development Skills (`tilelang-cuda-skills`)

Agent skills for drafting, inspecting, debugging, measuring, and optimizing
TileFoundry, TileLang, and Hopper/Blackwell CUDA / CuTe C++ programs. The
workflows focus on programming models and verifiable evidence from source,
compiler lowering, correctness tests, and hardware profilers.

Start with [tilelang-optimization-loop](skills/tilelang-optimization-loop/SKILL.md)
for an iterative kernel or operator task. It adapts
[KDA](https://github.com/mit-han-lab/kernel-design-agents)'s (mirrored as
[NVlabs/kda](https://github.com/NVlabs/kda)) contract, draft, executable plan,
candidate, validation, measurement, and promotion cycle across TileFoundry
co-design, TileLang lowering, and native CUDA / CuTe C++ escalation. Keep the
plan and candidate history in the task workspace. Analyze the supplied PyTorch
baseline through `torch.compile` graphs/generated code and profiling, then
connect each candidate's intended mechanism to its emitted implementation and
measured result. Use a specialist skill directly for a focused question.

For training operations, the loop's
[joint forward/backward mode](skills/tilelang-optimization-loop/references/joint-fwd-bwd.md)
keeps kernels and saved state aligned, validates all gradients, and selects the
pair using complete forward-plus-backward measurements. Use the
[checkpoint handoffs](skills/tilelang-optimization-loop/references/worker-handoff.md)
to give lighter workers a bounded baseline, candidate, or final-audit stage and
check the returned evidence before continuing.

The standalone [KernelWiki](https://github.com/mit-han-lab/KernelWiki) skill
supplies upstream Hopper/Blackwell implementation and hardware knowledge;
`tilelang-cuda-skills` materializes its pinned revision from
[skills/external.json](skills/external.json) (with `.git` stripped and
`REVISION` recorded) beside this suite's skills automatically. TileLang and CUDA
skills use a
[lightweight interface](skills/tilelang-optimization-loop/references/kernelwiki.md)
to connect source/configuration, lowering artifacts, hardware explanations, and
measured results. Query the upstream corpus as needed and keep experiment
evidence in the task workspace.

For model-, block-, or training-step co-design,
[designing-with-tilefoundry](skills/designing-with-tilefoundry/SKILL.md) models
composite graphs in authored HIR around opaque baseline `@module`s (PyTorch,
`torch.compile`, or third-party kernels), audits fusion boundaries,
forward-backward saved state (`tilefoundry autodiff --saved`), and explicit
`Reshard` communication-computation overlap (`tilefoundry analyze`), and
decomposes work into bounded subagent packets. Instead of relying on
TileFoundry's internal TIR lowering, the agent acts as the executable lowering
glue, iteratively swapping opaque modules into verified
[TileLang](skills/writing-tilelang-kernels/SKILL.md) or
[CuTe / CUTLASS C++](skills/cuda/SKILL.md) kernels gated by
`@runtime.module` (`tilefoundry check --json`) and GPU benchmarks.

## Get Started (`pip` installation)

Install PyTorch matching your host CUDA driver into a Python 3.12+ virtual
environment when executing GPU workloads, then install `tilelang-cuda-skills`:

```bash
python -m pip install tilelang-cuda-skills
```

Or directly from a Git checkout / tag:

```bash
python -m pip install "git+https://github.com/sablin39/tilelang-cuda-skills.git"
```

This installs the matched stable toolchain (`tilefoundry[all]==0.0.4`,
`tilelang==0.1.16`, `cmake`, `ninja`, `matplotlib`, and `nvidia-cutlass-dsl` on
Linux) together with the stdlib-only `tilelang-cuda-skills` CLI. Activate the
virtual environment (keeping its `bin` directory on `PATH`) when running
`tilefoundry` or `tilelang-cuda-skills`.

### Install the agent skills

List the bundled skills or materialize them into any skills directory (such as
`.agents/skills`, `.claude/skills`, or `.codex/skills`):

```bash
tilelang-cuda-skills skills list
tilelang-cuda-skills skills install --dest .agents/skills
```

To install across Kimi Code / Agents, Claude Code, and Codex in one step:

```bash
# Project-local (./.agents/skills, with workspace-relative symlinks in ./.claude/skills and ./.codex/skills):
tilelang-cuda-skills skills install --scope project --target all

# Global (~/.agents/skills, mirrored via symlinks into ~/.claude/skills and ~/.codex/skills):
tilelang-cuda-skills skills install --scope global --target all
```

Supported flags:

- `--target {agents,kimi,claude,codex,agy,cursor,dsh,all}`: select a specific CLI folder under `--scope` (`all` installs `agents`/`kimi`, `claude`, and `codex`; pass `agy`, `cursor`, or `dsh` explicitly when needed).
- `--force`: replace existing skill directories when updating an installation.
- `--symlink`: symlink skill directories instead of copying files (useful with editable checkouts: `python -m pip install -e .`).
- `--no-fetch` (alias `--no-kernelwiki`): skip fetching external skills declared in [skills/external.json](skills/external.json) (`KernelWiki`).
- `--no-deps` on `pip install`: if an environment already manages its own `torch` / `tilelang` build (or only needs the skill files), run `python -m pip install --no-deps tilelang-cuda-skills`.

Verify installed skill files, reachable links, `KernelWiki` structure/pin, and
Python toolchain metadata offline (read-only; pass `--no-env` to skip Python
distribution checks):

```bash
tilelang-cuda-skills skills check --dest .agents/skills
tilelang-cuda-skills skills check --scope global --target all
tilefoundry target list
```

`skills check` cannot establish that an active agent session loaded those files;
verify the agent's advertised skill list. Network access (including
`ALL_PROXY` / `all_proxy`) is inherited from the caller's environment during
`KernelWiki` fetches. For air-gapped or `--no-fetch` setups, clone
`https://github.com/mit-han-lab/KernelWiki.git` manually at the commit recorded
in [skills/external.json](skills/external.json) into `<skills-dir>/KernelWiki`
and verify with `python3 <skills-dir>/KernelWiki/scripts/query.py --tag nvfp4 --type kernel --compact`.

### Using with Humanize (`hmz`)

Humanize (`hmz`) resolves skills in precedence order (**workspace > flow role `_skills` > user home**):

1. **Project workspace (`hmz exec` and multi-worktree runs)**: materialize the 10 local skills plus pinned `KernelWiki` ([skills/external.json](skills/external.json), `.git` stripped) into `.agents/skills` with relative symlinks in `.claude/skills` and `.codex/skills`:
   ```bash
   cd /path/to/task-repo
   tilelang-cuda-skills skills install --scope project --target all --force
   hmz exec ...
   ```
2. **User home (`hmz chat` and local harnesses)**: install into `~/.agents/skills` (mirrored to `~/.claude/skills` and `~/.codex/skills`; add `--target agy` for Antigravity):
   ```bash
   tilelang-cuda-skills skills install --scope global --target all --force
   ```
3. **Flow role `_skills` (Git URL or `#<skill>`)**: every directory under `skills/<name>/SKILL.md` matches its kebab-case `name:`, so an `hmz` `Agent` role can mount the full suite or a single skill directly from Git:
   ```python
   class Executor(Agent):
       _skills = ("https://github.com/sablin39/tilelang-cuda-skills",)  # or "...#cuda"
   ```
   *(To bundle `KernelWiki` inside a local flow directory too, run `tilelang-cuda-skills skills install --dest .hmz/flows/<flow>/skills --force`.)*

## Included skills

| Skill | Use it for |
| --- | --- |
| [tilelang-optimization-loop](skills/tilelang-optimization-loop/SKILL.md) | End-to-end experiment contract, baseline diagnosis, planning, lowering verification, validation, benchmarking, and promotion |
| [designing-with-tilefoundry](skills/designing-with-tilefoundry/SKILL.md) | System/operator HIR (`v0.0.4`), lexical placement sugar, opaque-kernel co-design (fusion, saved state, comm-comp overlap), subagent task derivation, and `@runtime.module` verification |
| [cuda](skills/cuda/SKILL.md) | Native CUDA and CuTe / CUTLASS C++ builds (`sm_90a`, `sm_100a`, `sm_103a`, `sm_120a`), `%globaltimer` Perfetto warp tracing, `compute-sanitizer`, Nsight, and local PTX 9.5 / CUDA 13.5 docs |
| [writing-tilelang-kernels](skills/writing-tilelang-kernels/SKILL.md) | TileLang `0.1.16` lazy PrimFunc factories, eager JIT (`T.const` + `T.empty`), tensor contracts, and runnable templates |
| [writing-tilelang-design-docs](skills/writing-tilelang-design-docs/SKILL.md) | Human-facing implementation proposals and reports with data-flow, pipeline, lifetime, compiler, and runtime visuals |
| [debugging-tilelang-programs](skills/debugging-tilelang-programs/SKILL.md) | Runtime failure triage, `tvm.tirx` / `tvm.s_tir` pass & buffer-lifetime analysis, `TL_LOWER_TRACE`, and AutoDD |
| [profiling-tilelang-programs](skills/profiling-tilelang-programs/SKILL.md) | `do_bench` timing backends (`event`, `cupti`, `cudagraph`, `wall`), L2 cache calibration, and warp-level IKET traces |
| [torch-profiling-tilelang-programs](skills/torch-profiling-tilelang-programs/SKILL.md) | PyTorch / `torch.compile` Inductor graph & code inspection, `torch.profiler` timelines, and allocator memory snapshots |
| [optimizing-tilelang-programs](skills/optimizing-tilelang-programs/SKILL.md) | `T.Pipelined`, swizzles, `T.WSSchedule` / role-based warp specialization, autotuning, and escalation to CuTe C++ |
| [testing-fwd-bwd-kernels](skills/testing-fwd-bwd-kernels/SKILL.md) | `torch.autograd.Function` mechanics, packed-varlen zero-recompilation checks, multi-output saved state, atomic gradient resets, and backward parity |
| [KernelWiki](https://github.com/mit-han-lab/KernelWiki) *(pinned via [skills/external.json](skills/external.json))* | Hopper/Blackwell hardware mechanisms, tcgen05/TMEM/CLC/NVFP4 patterns, and upstream CUTLASS/FlashAttention/DeepGEMM/vLLM/SGLang references |

## Toolchain baselines and host dependencies

- **TileFoundry `0.0.4` stable** (`tilefoundry[all]==0.0.4` on PyPI): registers
  `cpu.Target`, `cuda.Target`, `amx.Target`, `ane.Target`, and `metal.Target`
  (`tilefoundry target list`), with reverse-mode `tilefoundry autodiff --saved`,
  `@autodiff.register(Module)`, lexical placement sugar,
  `tilefoundry tutorial training`, and `@runtime.module` `tilefoundry check`.
  Re-verify the workflow probes in
  [designing-with-tilefoundry](skills/designing-with-tilefoundry/SKILL.md)
  whenever bumping the version pin.
- **TileLang `0.1.16` stable** (`tilelang==0.1.16` on PyPI): bundled TVM
  `0.25.dev0` (`tvm.tirx` / `tvm.s_tir` namespaces), CUDA dialect-owned hints on
  `T.Kernel` / `T.copy` / `T.gemm`, `T.gemm_blockscaled`, explicit async
  `T.wgmma_gemm` / `T.tcgen05_gemm`, typed `T.WSSchedule` and role-based auto
  warp specialization, `PassConfigKey.TL_EMIT_LINE_DIRECTIVES` level `2`,
  process-pool `par_compile`, and `do_bench` `event`/`cupti`/`cudagraph`/`wall`
  backends. `matplotlib` (included in default dependencies and
  [requirements.txt](requirements.txt)) powers layout images and HTML memory
  timelines; text layout inspection, JSON memory export, and the stdlib-only
  tensor-lifetime SVG renderer work without it.
- **CUDA and CuTe / CUTLASS C++ ([skills/cuda](skills/cuda/SKILL.md))**
  (originally adapted from
  [`technillogue/ptx-isa-markdown`](https://github.com/technillogue/ptx-isa-markdown),
  together with [scripts/scrape_cuda_docs.py](scripts/scrape_cuda_docs.py)):
  covers Hopper/Blackwell launch contracts (`-arch=sm_90a` / `-arch=sm_100a` /
  `-arch=sm_103a` / `-arch=sm_120a`, >48 KB dynamic SMEM, CTA clusters, PyTorch
  `load_inline`), Compute Sanitizer, Nsight Compute/Systems, NVTX 3, and a
  zero-dependency **`%globaltimer` + `%smid` to Perfetto JSON** in-kernel warp
  timeline tracer. TileFoundry modeling and TileLang kernels need no separate
  CUTLASS C++ checkout; when lowering directly in CuTe / CUTLASS C++,
  [cute-cutlass-cpp.md](skills/cuda/references/cute-cutlass-cpp.md)'s
  `ensure_cutlass_includes()` honors `CUTLASS_ROOT` or shallow-clones a pinned
  stable `NVIDIA/cutlass` release (`v4.9.0` by default, override via
  `CUTLASS_TAG`) into `${XDG_CACHE_HOME:-~/.cache}/tilelang-cuda-skills/cutlass-<tag>`.
  Versioned offline snapshots of PTX ISA 9.5 and CUDA 13.5 Runtime/Driver APIs
  ship in `skills/cuda/references/`; install `.[docs]` or
  [requirements-dev.txt](requirements-dev.txt) to refresh them via
  [scripts/scrape_cuda_docs.py](scripts/scrape_cuda_docs.py). Host CUDA drivers,
  `nvcc`, Compute Sanitizer, Nsight Compute, and Nsight Systems are external
  host installations. The tracked `.vscode` directory provides editor
  highlighting configuration.

## Stage handovers, search tools, and maintenance

The optimization loop routes by the current decision question and consumes
specialist findings before the next experiment. Its
[stage report](skills/tilelang-optimization-loop/references/stage-handoff.md)
records matching source/context, findings, checks, artifacts, and the next
route; the handoff checker detects stale evidence and unresolved promotion gates
without claiming to verify reported ground truth. Reusable findings feed a
scoped
[maintenance loop](skills/tilelang-optimization-loop/references/improving-the-suite.md)
with reproducer, owning reference, affected and nearby cases, and an
accept/reject decision while keeping raw task evidence outside delivered skills.

For optional `ncu-report-skill` integration, see
[external tool integration](skills/tilelang-optimization-loop/references/external-tools.md).
For broad tiling searches, use the
[calibrated cost model](skills/tilelang-optimization-loop/references/cost-model.md),
[measurement recipes](skills/profiling-tilelang-programs/references/microbenchmark-calibration.md),
and [tensor constraint guidance](skills/tilelang-optimization-loop/references/constraint-pruning.md),
which separate hardware reference limits, measured service profiles, proven
infeasibility, and budget-based deferral (Z3, CP-SAT, and ISL integration uses
the task environment's existing libraries without adding default dependencies).

Source-checkout verification and distribution builds:

```bash
python3 scripts/skill_layout.py check skills
python3 -m unittest discover -s tests -v
python3 -m build
```
