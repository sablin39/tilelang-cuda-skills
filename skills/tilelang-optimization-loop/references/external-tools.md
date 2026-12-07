# Working with TileFoundry, KernelWiki, and ncu-report-skill

How the suite's optional system-modeling, architecture-knowledge, and NCU-diffing layers fit around the task workspace's correctness and benchmark harness.

## Component responsibilities

| Component | Role |
| --- | --- |
| `tilelang-optimization-loop` | Task contract, PyTorch/`torch.compile` baseline audit, candidate planning, experiment ledger, and promotion gates |
| `designing-with-tilefoundry` | Authored model/step HIR, opaque `@module` + `@autodiff.register(Module)` boundaries, fusion / saved-state / `Reshard` overlap co-design, subagent task derivation, and `@runtime.module` verification |
| `tilelang/*` specialists | TileLang `v0.1.16` implementation, `tvm.tirx` lowering inspection, `autograd.Function` testing, `do_bench` / IKET profiling, and schedule/autotuning |
| `cuda` (`cuda_skill`) | Pinned CuTe / CUTLASS C++ builds (`external/TileFoundry/third_party/cutlass/include`), `%globaltimer` Perfetto warp tracing, `compute-sanitizer`, and Nsight (`ncu` / `nsys` / NVTX 3) |
| `KernelWiki` | Standalone Hopper/Blackwell hardware mechanism and upstream PR/kernel knowledge base (`~/.agents/skills/KernelWiki`) |
| `ncu-report-skill` (optional) | Automated extraction and before/after diffing of `.ncu-rep` files when installed |

Keep task artifacts (`docs/draft.md`, `docs/plan.md`, `candidates/`, `candidates.jsonl`, `benchmark.csv`, `runs/`) inside the task workspace — never inside the skill suite checkout.

## TileFoundry boundary (system co-design + agent lowering glue)

Use [designing-with-tilefoundry](../../designing-with-tilefoundry/SKILL.md) when decisions span multi-op fusion cuts, forward-backward saved-state compression (`tilefoundry autodiff --saved`), distributed sharding / comm-comp overlap, or decomposing a layer stack into parallel subagent packets.

- TileFoundry ships as a pinned submodule (`external/TileFoundry`) bundling `third_party/cutlass` headers; `scripts/install-skills.sh` installs `tilefoundry`, `tilefoundry-nvidia`, `tilefoundry-apple`, `cmake`, and `ninja` into the selected venv.
- Do **not** rely on TileFoundry's internal TIR lowering for production GPU binaries. Lower selected opaque `@module`s in **TileLang** or **pinned CuTe / CUTLASS C++** ([cute-cutlass-cpp.md](../../cuda_skill/references/cute-cutlass-cpp.md)) and gate them with `@runtime.module` (`tilefoundry check`) and GPU benchmarks.

## KernelWiki lookup

Follow [kernelwiki.md](kernelwiki.md) to query Hopper/Blackwell hardware mechanisms and upstream CUTLASS / TileLang / FlashAttention / vLLM implementations, then verify applicability against your active compiler lowering and GPU measurements.

## Optional `ncu-report-skill` integration

Collect bounded single-launch `.ncu-rep` reports using [profiling-and-globaltimer.md](../../cuda_skill/references/profiling-and-globaltimer.md). When an external `ncu-report-skill` checkout is available, pass `NCU_PYTHON_DIR` (Nsight Compute's `extras/python` directory containing `ncu_report.py`) explicitly and guard on the checkout path:

```bash
NCU_PYTHON_DIR=/opt/nvidia/nsight-compute/2025.3.1/extras/python   # discover on host
if [ ! -f "${NCU_REPORT_SKILL_ROOT:-}/helpers/analyze_reports.py" ]; then
  echo "ncu-report-skill absent; inspect with 'ncu --import report.ncu-rep --page details --csv'" >&2
  exit 1
fi
PYTHONPATH="$NCU_PYTHON_DIR${PYTHONPATH:+:$PYTHONPATH}" \
  python "$NCU_REPORT_SKILL_ROOT/helpers/analyze_reports.py" \
  --run-dir "$PROFILE_RUN_DIR" --report "$NCU_REPORT_PATH" --tag baseline
```

Verify that the helper selected the intended single launch action rather than defaulting silently to range 0 / action 0, and treat NCU stall counters as hypotheses to confirm with uninstrumented latency benchmarks.
