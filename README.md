# GPU Development Skills

Agent skills for drafting, inspecting, debugging, measuring, and optimizing
TileLang and CUDA programs. The workflows focus on programming models and
evidence from source, lowering, tests, and profilers.

Start with [tilelang-optimization-loop](skills/tilelang-optimization-loop/SKILL.md)
for an iterative TileLang task. It adapts [KDA](https://github.com/mit-han-lab/kernel-design-agents)'s (mirrored as [NVlabs/kda](https://github.com/NVlabs/kda)) contract, draft, executable plan,
candidate, validation, measurement, and promotion cycle to TileLang lowering.
Keep the plan and candidate history in the task workspace. Analyze the supplied
PyTorch baseline through `torch.compile` graphs/generated code and profiling,
then connect each candidate's intended mechanism to its emitted implementation
and measured result. Use a specialist directly for a focused question.

For training operations, the loop's [joint forward/backward mode](skills/tilelang-optimization-loop/references/joint-fwd-bwd.md)
keeps kernels and saved state aligned, validates all gradients, and selects
the pair using complete forward-plus-backward measurements.
Use the [checkpoint handoffs](skills/tilelang-optimization-loop/references/worker-handoff.md)
to give lighter workers a bounded baseline, candidate, or final-audit stage
and check the returned evidence before continuing.

The standalone [KernelWiki](https://github.com/mit-han-lab/KernelWiki) skill
supplies upstream implementation and hardware knowledge; the installer sets it
up next to this suite's skills. TileLang skills use a
[lightweight interface](skills/tilelang-optimization-loop/references/kernelwiki.md) to connect
source/configuration, lowering artifacts, hardware explanations, and measured
results. Query the upstream corpus as needed and keep experiment evidence in
the task workspace.

For model-, block-, or training-step co-design,
[designing-with-tilefoundry](skills/designing-with-tilefoundry/SKILL.md) models
composite graphs in authored HIR around opaque baseline `@module`s (PyTorch,
`torch.compile`, or third-party kernels), audits fusion boundaries,
forward-backward saved state (`tilefoundry autodiff --saved`), and explicit
`Reshard` communication-computation overlap (`tilefoundry analyze`), and
decomposes work into bounded subagent packets. Instead of relying on
TileFoundry's internal TIR lowering, the agent acts as the executable lowering
glue — iteratively swapping opaque modules into verified
[TileLang](skills/tilelang/writing-tilelang-kernels/SKILL.md) or
[pinned CuTe / CUTLASS C++](skills/cuda_skill/SKILL.md) kernels gated by
`@runtime.module` (`tilefoundry check`) and GPU benchmarks.

## Install the suite

[scripts/install-skills.sh](scripts/install-skills.sh) installs the skills for
Kimi Code, Claude Code, and Codex, verifies KernelWiki, and installs pinned
TileFoundry core, NVIDIA and Apple packages with CUTLASS source and cmake/ninja.
It creates/reuses a Python 3.12+ virtual environment at `<suite>/.venv` by
default. Python 3.12+ must be available on the host.

Quick install, no clone needed — the script fetches the suite into
`~/.local/share/tilelang-cuda-skills` and symlinks from there:

```bash
curl -fsSL https://raw.githubusercontent.com/sablin39/tilelang-cuda-skills/main/scripts/install-skills.sh | bash -s -- --scope global
```

Rerunning the same command updates the cached suite and every installed CLI at
once, and moves TileFoundry to the commit the suite records. Override the
source with `$SUITE_URL`, `$SUITE_REF`, and `$SUITE_CACHE`. The installer never
updates TileFoundry to upstream main: it checks out the submodule gitlink and
reinstalls matching editable packages. A failed cache update stops installation.
When running from an existing checkout, update that checkout first.

Global install from a checkout — canonical location `~/.agents/skills`,
mirrored with symlinks into `~/.claude/skills` and `~/.codex/skills`:

```bash
./scripts/install-skills.sh --scope global --target all
```

Project-local install — run from the task project's root; installs into
`./.agents/skills`, `./.claude/skills`, and `./.codex/skills`:

```bash
/path/to/suite/scripts/install-skills.sh --scope project --target all
```

To use an existing virtual environment instead of `<suite>/.venv`, pass
`--python /path/to/venv/bin/python` to installation and subsequent checks.
The script bootstraps pip with `ensurepip` when needed, including in a venv
created without pip. It does not install into the system Python.

Skills are symlinked by default, so a `git pull` of this suite updates every
installed CLI at once; pass `--copy` for a snapshot. The script repairs what it
finds: broken symlinks, pre-installed directories conflicting with symlink
mode, and a KernelWiki checkout with no readable commit or one behind the
remote (removed and reinstalled). Audit without changing anything via
`--check-only`.

KernelWiki is verified with its official smoke test
(`scripts/query.py --tag nvfp4 --type kernel --compact`). It is installed per
its official instructions — a standalone clone whose root is the skill
directory — at `~/.agents/skills/KernelWiki` in both scopes; project-scope
installs link it into each project skills directory from there.

Network access, proxy variables included, is inherited from the caller's
environment — set or unset `ALL_PROXY`/`all_proxy` before running as your
network requires.

## Initialize KernelWiki manually

Without the script, clone it per its official instructions — the clone root is
the skill directory:

```bash
git clone --depth 1 https://github.com/mit-han-lab/KernelWiki.git ~/.agents/skills/KernelWiki
python3 ~/.agents/skills/KernelWiki/scripts/query.py pipeline --type technique --limit 3 --compact
```

Record the Wiki revision (`git -C ~/.agents/skills/KernelWiki rev-parse HEAD`)
in task evidence for reproducible runs; update the clone deliberately when
adopting upstream changes. Query scripts work without extra pip dependencies.
Copied installs rewrite cross-skill Markdown links for the flat layout.
Keep the full suite checkout available for vendored tools; copied skills contain
their own documentation and helpers.

## TileFoundry

TileFoundry ships as a pinned submodule at `external/TileFoundry`. The installer
initializes its recursive dependencies even when the core is already at the
pin but CUTLASS is missing. It installs core and both bundled vendor packages
together, replaces older installations in the selected environment, and removes
obsolete root `tilefoundry.egg-info` metadata from the old monolithic layout.

Installation verifies matching package versions, editable source/import paths,
CLI and target entry points, cmake/ninja executables, and a successful
`tilefoundry target list` with CPU, CUDA, AMX, ANE, and Metal registration. A receipt in the
environment records the checked source pin. `--check-only` verifies that receipt
and the installed metadata without fetching, installing, or importing target
implementations. An environment installed manually has no receipt until the
installer verifies it. These checks do not compile or execute a GPU kernel.

For example, install and check a task environment:

```bash
SUITE=...   # checkout/cache root
TASK_ENV=/path/to/venv
"$SUITE/scripts/install-skills.sh" --python "$TASK_ENV/bin/python" --scope project
"$SUITE/scripts/install-skills.sh" --python "$TASK_ENV/bin/python" --scope project --check-only
"$TASK_ENV/bin/tilefoundry" target list
```

Runtime headers ship with their owning packages. CUDA execution also needs a
compatible driver and host CUDA toolkit (`nvcc`); the installer does not install
drivers or the CUDA toolkit. Activate the selected environment (including its
`bin` directory on `PATH`) when using TileFoundry. A src-only `PYTHONPATH`
override does not load a different vendor package.

After updating a suite checkout, rerun its installer to update the pinned source
and Python packages together. For the default environment:

```bash
"$SUITE/scripts/install-skills.sh" --scope global
"$SUITE/scripts/install-skills.sh" --scope global --check-only
```

Bump the pin deliberately and re-verify the workflow at each new commit — the
probes are in [designing-with-tilefoundry](skills/designing-with-tilefoundry/SKILL.md).

For optional ncu-report-skill integration and Kernel Design Agents conventions,
see [external tool integration](skills/tilelang-optimization-loop/references/external-tools.md).

## TileLang skills

| Skill | Use it for |
| --- | --- |
| [designing-with-tilefoundry](skills/designing-with-tilefoundry/SKILL.md) | System/operator HIR, opaque-kernel co-design (fusion, saved state, comm-comp overlap), subagent task derivation, and `@runtime.module` verification |
| [writing-tilelang-kernels](skills/tilelang/writing-tilelang-kernels/SKILL.md) | TileLang `0.1.16` lazy PrimFunc factories, eager JIT (`T.const` + `T.empty`), tensor contracts, and runnable templates |
| [writing-tilelang-design-docs](skills/tilelang/writing-tilelang-design-docs/SKILL.md) | Human-facing implementation proposals and reports with data-flow, pipeline, lifetime, compiler, and runtime visuals |
| [debugging-tilelang-programs](skills/tilelang/debugging-tilelang-programs/SKILL.md) | Runtime failure triage, `tvm.tirx` / `tvm.s_tir` pass & buffer-lifetime analysis, `TL_LOWER_TRACE`, and AutoDD |
| [profiling-tilelang-programs](skills/tilelang/profiling-tilelang-programs/SKILL.md) | `do_bench` timing backends (`event`, `cupti`, `cudagraph`, `wall`), L2 cache calibration, and warp-level IKET traces |
| [torch-profiling-tilelang-programs](skills/tilelang/torch-profiling-tilelang-programs/SKILL.md) | PyTorch / `torch.compile` Inductor graph & code inspection, `torch.profiler` timelines, and allocator memory snapshots |
| [optimizing-tilelang-programs](skills/tilelang/optimizing-tilelang-programs/SKILL.md) | `T.Pipelined`, swizzles, `T.WSSchedule` / role-based warp specialization, autotuning, and escalation to pinned CuTe C++ |
| [testing-fwd-bwd-kernels](skills/tilelang/testing-fwd-bwd-kernels/SKILL.md) | `torch.autograd.Function` mechanics, multi-output saved state, atomic gradient resets, and independent backward checks |

Analyze the existing PyTorch baseline (or composite HIR graph), draft a kernel,
verify its lowering, validate against an independent reference, benchmark under
controlled conditions, and iterate from measured evidence.

The TileLang skills target **TileLang `0.1.16` stable** (`640fdcae`, bundled TVM
`0.25.dev0` with `tvm.tirx` / `tvm.s_tir` namespaces, CUDA dialect-owned hints
on `T.Kernel` / `T.copy` / `T.gemm`, `T.gemm_blockscaled`, explicit async
`T.wgmma_gemm` / `T.tcgen05_gemm`, typed `T.WSSchedule` and role-based auto warp
specialization, `PassConfigKey.TL_EMIT_LINE_DIRECTIVES` level `2`, process-pool
`par_compile`, and `do_bench` `event`/`cupti`/`cudagraph`/`wall` backends).
Verify the active environment version when working against custom upstream branches.

## Extra Python dependencies

Assume PyTorch and TileLang are installed. Install the extra visualization
dependency into the selected environment:

```bash
python -m pip install -r requirements.txt
```

[requirements.txt](requirements.txt) includes Matplotlib for layout images and
HTML memory timelines. Text layout inspection and JSON memory export work
without it. The tensor-lifetime SVG renderer uses only the Python standard
library. To refresh the local PTX ISA and CUDA Runtime/Driver API Markdown
snapshots via [scripts/scrape_cuda_docs.py](scripts/scrape_cuda_docs.py),
install [requirements-dev.txt](requirements-dev.txt) (`python -m pip install -r requirements-dev.txt`).
CUDA toolkit tools, Compute Sanitizer, Nsight Compute, and Nsight
Systems are external installations, outside these pip requirements.
The suite installer also installs TileFoundry into its default virtual
environment or the environment selected by `--python` (see
[TileFoundry](#tilefoundry)). Use that environment for its compatibility checks.

## CUDA and pinned CuTe / CUTLASS C++ skill

[CUDA development](skills/cuda_skill/SKILL.md) (originally adapted from
[`technillogue/ptx-isa-markdown`](https://github.com/technillogue/ptx-isa-markdown),
together with [scripts/scrape_cuda_docs.py](scripts/scrape_cuda_docs.py)) covers native CUDA and **CuTe /
CUTLASS C++** builds against TileFoundry's vendored
`external/TileFoundry/third_party/cutlass/include` headers, Hopper/Blackwell
launch contracts (`-arch=sm_90a` / `-arch=sm_100a` / `-arch=sm_103a` / `-arch=sm_120a`, >48 KB SMEM, clusters,
PyTorch `load_inline`), Compute Sanitizer, Nsight Compute/Systems, NVTX 3, and a
zero-dependency **`%globaltimer` + `%smid` → Perfetto JSON** in-kernel warp
timeline tracer. Versioned offline snapshots of PTX ISA 9.5 and CUDA 13.5
Runtime/Driver APIs ship in its references; pair them with `KernelWiki` for
Hopper/Blackwell architecture mechanisms.

The tracked `.vscode` directory provides editor highlighting configuration.

## Stage handovers and maintenance

The loop routes by the current decision question and consumes specialist
findings before the next experiment. Its [stage report](skills/tilelang-optimization-loop/references/stage-handoff.md)
records matching source/context, findings, checks, artifacts and the next route.
The checker detects stale evidence and unresolved promotion gates; it does not
verify the truth of reported results. Reports link into the existing ledger;
single questions do not require this machinery.

Reusable findings feed a scoped [maintenance loop](skills/tilelang-optimization-loop/references/improving-the-suite.md)
with reproducer, owning reference, affected and nearby cases, and an accept/reject
decision. Raw task evidence stays outside delivered skills.

`--check-only` is offline and read-only. It checks selected installation files,
reachable links, missing/stale copies, KernelWiki structure, vendored
pin/CUTLASS presence and the selected TileFoundry environment, returning nonzero
on failure. It cannot establish that the active agent discovered those files;
verify its advertised skill list.
Source-only checks and helper tests:

```bash
python3 scripts/skill_layout.py check skills
python3 -m unittest discover -s tests -v
```

For broad tiling searches, use the [calibrated cost model](skills/tilelang-optimization-loop/references/cost-model.md),
[measurement recipes](skills/tilelang/profiling-tilelang-programs/references/microbenchmark-calibration.md)
and [tensor constraint guidance](skills/tilelang-optimization-loop/references/constraint-pruning.md).
They distinguish hardware reference data, measured service profiles, proven
infeasibility and budget-based deferral. Z3, CP-SAT and ISL integration uses
the task environment's existing libraries; no new default dependency is added.
