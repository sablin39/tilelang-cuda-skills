# AGENTS.md — maintaining the TileLang/CUDA skills suite

This repo is the source of the `tilelang-cuda-skills` Python package and agent
skills suite for TileFoundry, TileLang, and CUDA / CuTe C++ kernel work. The
**deliverables** are `skills/`, `src/tilelang_cuda_skills/`, `pyproject.toml`,
`setup.py`, `MANIFEST.in`, `README.md`, `scripts/` (`scrape_cuda_docs.py`,
`skill_layout.py`), `requirements*.txt`, and `tests/`. Everything under
`evals/` is local-only evidence: gitignored, pruned from `MANIFEST.in`, never
shipped, existing only in this working copy.

## Non-negotiable rules

1. **Delivery boundary.** Tracked files (above all anything in `skills/` or
   `src/`) must never reference `evals/` paths. Skill docs state conclusions as
   current behavior; provenance (dates, pins, issue/PR numbers) lives in this
   file and the local records. Before every commit, build, and push:
   `git grep -n "evals/" -- . ':!evals' ':!AGENTS.md'` must print nothing.
   (This AGENTS.md is maintainer-facing and is the one allowed exception.)
2. **Staging discipline.** Stage explicit paths only, and read `git status`
   first. A dependency bump commits `pyproject.toml`, `requirements.txt`,
   `src/tilelang_cuda_skills/skills.py` (`EXPECTED_PACKAGES`),
   `skills/external.json` (when bumping `KernelWiki`), `AGENTS.md`, and
   the touched skill/test files.
3. **Pin stable PyPI releases deliberately.** Never float `tilefoundry` or
   `tilelang` unbounded in `pyproject.toml`. Bump deliberately to a verified
   stable release, run the verification ritual below, then commit.
4. **No changelog in the suite.** Delivered skills state current behavior only.
   Do not add commit hashes, PR/issue numbers, "bumped on" paragraphs, or
   verification-date walls to `skills/`. Write the delta in the commit message
   instead: what changed upstream, what was re-verified, and what still
   reproduces. This file keeps the current pins and tracked-issue status.

## Branch names and change descriptions

- Use a purpose prefix (`feat/`, `fix/`, `docs/`, or `chore/`) and lowercase,
  hyphen-separated words naming the affected area and concrete behavior.
- Avoid generic names such as `updates`, `improvements`, `work`, or a task
  nickname. An issue number can supplement a descriptive name, not replace it.
- Make commit subjects and PR titles identify the same concrete change.
  Explain the resulting behavior and relevant validation in the body.

## Packaging and environment facts (save yourself rediscovery)

- **Zero git submodules.** Both `tilefoundry[all]==0.0.4` (`tilefoundry`,
  `tilefoundry-nvidia`, `tilefoundry-apple`) and `tilelang==0.1.16` install from
  PyPI via `pyproject.toml`. `nvidia-cutlass-dsl` is guarded with
  `; platform_system == 'Linux'` because `nvidia-cutlass-dsl-libs-cu12` does not
  publish macOS wheels.
- **Flat `skills/<name>/SKILL.md` layout, kebab-case naming, & `skills/external.json`.**
  All 10 local skills live directly at `skills/<name>/SKILL.md`, and every
  directory name equals its kebab-case `SKILL.md` `name:` field (`cuda`,
  `designing-with-tilefoundry`, `tilelang-optimization-loop`, etc.) so Humanize
  (`hmz`) `_inside()`, `#<skill>` selectors, virtual-home deduplication, and
  DeepSeek Harness (`dsh`) `_native()` all agree 1-to-1. External skill
  repositories (`KernelWiki`) are pinned by exact 40-hex Git commit SHA in
  `skills/external.json` (matching `tirx-harness`), bundled into wheels by
  `SkillsBuildPy`, and materialized directly into `--dest` with `.git` stripped
  and `REVISION` recorded (never mutating `$HOME` behind `--dest`).
- **Stdlib-only CLI (`tilelang-cuda-skills`).** `src/tilelang_cuda_skills/`
  imports only the Python standard library so `pip install --no-deps .` still
  provides `tilelang-cuda-skills skills list|install|check` in environments that
  manage their own custom `torch` or `tilelang` builds.
- **On-demand stable CUTLASS C++ headers.** We do not rely on TileFoundry's
  internal CUDA codegen and do not vendor CUTLASS inside the wheel. When an
  agent lowers a kernel in CuTe / CUTLASS C++, `cuda`'s
  `ensure_cutlass_includes()` (`skills/cuda/references/cute-cutlass-cpp.md`)
  uses `CUTLASS_ROOT` if set or shallow-clones a pinned stable `NVIDIA/cutlass`
  tag (`v4.9.0` default, override via `CUTLASS_TAG`) into
  `${XDG_CACHE_HOME:-~/.cache}/tilelang-cuda-skills/cutlass-<tag>`. Do not point
  `CUTLASS_ROOT` at `tilelang/3rdparty/cutlass` (`v4.1.0`) for `sm_103a` or
  `sm_120a` work.
- Put `<venv>/bin` on `PATH` when invoking CLIs or native builds (`cmake`,
  `ninja`, `tilefoundry`, `tilelang-cuda-skills`).
- GPU runs: `CUDA_VISIBLE_DEVICES=0`.
- `tilefoundry check`: repeat `--expected` per output file; comma-joined paths
  parse as one path.

## Current toolchain pins and bump ritual

- **TileFoundry**: `0.0.4` stable (`v0.0.4`, tag `d027a32a8827`, audited 2026-12-08).
- **TileLang**: `0.1.16` stable (`640fdcae`, bundled TVM `0.25.dev0` with
  `tvm.tirx` / `tvm.s_tir`).
- **Default on-demand CUTLASS C++ tag**: `v4.9.0` (`0383f97e1618`, audited
  2026-12-08 across `SM90`/`SM100`/`SM103`/`SM120` headers).
- **Pinned `KernelWiki` (`skills/external.json`)**: `b6b4301f15e8ce6955a56776690643ce5db369e6`
  (audited 2026-12-08).
- **Offline CUDA/PTX doc snapshots**: PTX ISA `9.5` (14 chapters, 512 sections)
  and CUDA `13.5` Runtime (38 modules, 71 structs/unions) & Driver (48 modules,
  102 structs/unions), scraped via `scripts/scrape_cuda_docs.py`.

### Upstream `TileFoundry 0.0.4` notes & `#393` merge lessons (2026-12-08)

- `#394` (`4d2334fb`) fixed `analyze --memory` on `tf.bitcast` of per-CTA
  `Varying` nested swizzled shared-memory rings (`per_copy` in `bitcast.py`).
- `#393` (`b2717a5e`, `tilefoundry tutorial training`, rewritten by Zheng QiHang
  in `babf0037`) established key upstream conventions now taught in
  `designing-with-tilefoundry`:
  1. Canonical `0.0.4` authored `@func` annotations and `tf.reshard` layouts use
     **lexical placement sugar** (`Tensor[(TOKENS @ mesh.cp, WIDTH), "bf16", "gmem"]`,
     unmarked `Broadcast` `(TOKENS, WIDTH)`, `@ {mesh.tp @ P("sum")}`,
     `@ {cta.row @ V()}`, `layout @ mesh[s]`) bound to class-body `mesh = MESH`
     (`LexicalMeshReferenceRule`), reserving `ShardLayout.from_logical` for
     Python-level `@typeinfer.register` callbacks (`#360` noted plans to make
     `from_logical` private).
  2. `tilefoundry autodiff --saved` reports per-device local shard bytes and two
     totals (`held` vs `parameters`); `differentiate` builds no loss or step, so
     combined `fwd + bwd` `analyze` runs on an authored `Step` `@module`.
  3. `@autodiff.register(Module)` is preferred over `@autodiff.register(Op)` so
     outer `--recompute` selectors cannot re-enter the module and re-run the
     forward kernel during backward to recover `lse`; `differentiate` trusts
     custom rules without checking gradient math (`@evaluator.register` +
     `torch.autograd.grad` and `tilefoundry check` verify correctness).
  4. Per-slot `--recompute Root.layers.i` cuts `ModuleList` loops into runs and
     refuses subtrees taking `ConstTensor` parameters (`passes.md §7.4`).
  5. `#374` (`examples/kimi_k3_fp8_training`) documented static HIR boundaries:
     synchronous `ON_RETURN` multi-stage TMA, unmodeled SM100 `tcgen05`
     (`smem -> tmem`) and `2x`-`4x` CTA-cluster TMA multicast read sharing,
     non-`RCEIL` built-in `f8e8m0` casts, and uniform `ShardLayout` rank splits.

### Bump ritual when upgrading `tilefoundry` or `tilelang`

1. Update version pins in `pyproject.toml`, `requirements.txt`, and
   `EXPECTED_PACKAGES` in `src/tilelang_cuda_skills/skills.py`.
2. Reinstall in the test environment and verify CLI target registration:
   `tilefoundry target list` (`cpu`, `cuda`, `amx`, `ane`, `metal`),
   `tilefoundry spec`, `tilefoundry tutorial`, `tilefoundry analyze --help`,
   `tilefoundry autodiff --help`, `tilefoundry check --help`.
3. Re-run the co-design + twin probe (`analyze`, `autodiff --saved`,
   `differentiate` + `evaluator.evaluate` vs `torch.autograd.grad`, and
   `@runtime.module` `tilefoundry check --json`).
4. Build sdist + wheel (`python3 -m build`), install the wheel into a clean
   disposable directory/venv, and test `tilelang-cuda-skills skills list`,
   `skills install --dest ...`, and `skills check --dest ...`.
5. Run `python3 scripts/skill_layout.py check skills`,
   `python3 -m unittest discover -s tests -v`, and
   `git grep -n "evals/" -- . ':!evals' ':!AGENTS.md'`.

## Contributing fixes to upstream projects

1. **Diagnose the model, not the number.** Ask what quantity is priced, at
   which level, against whose rates, and what one unit of it means.
2. **Read the normative spec before the code.** Keep "make the code match the
   spec" separate from "change the spec".
3. **Grep the vocabulary and conventions first.**
4. **Audit duplicate paths.** Unify at the seam rather than patching one caller.
5. **Reproduce at deployment scale, and sweep the dimension.**
6. **Keep changes separable.** One concern per commit and per PR.
7. **Read the merge, not just the approval.** Diff the branch against the merged
   state and extract every model, contract, and format decision the maintainer
   made; fold conclusions back into `skills/` and provenance into this file.
8. **Verification is part of the contribution.**
9. **Match the layout to the medium.** Hard-wrap commit bodies; write unbroken
   paragraphs in forge PR/issue descriptions.
10. **Follow the project's review mechanics.**

## Trust invariants the skills assert — keep them true

- **`predicted-ns` is a model, never a verdict.** Rank HIR variants by logical
  traffic/FLOP/saved-state diffs and ideal references; decide promotions
  strictly on GPU correctness and uninstrumented benchmark gates.
- **Commands are the contract.** Re-verify CLI outputs at each bumped release.
- **Agent-as-glue lowering replaces TileFoundry `schedule` / `finalize`.**
  TileFoundry owns authored HIR semantics, opaque `@module` +
  `@autodiff.register(Module)` saved-state accounting, explicit `Reshard`
  collective modeling, static cost analysis, and `@runtime.module` checking.
  Executable GPU kernels are authored in TileLang (`0.1.16`) or CuTe / CUTLASS
  C++ (`ensure_cutlass_includes()`, `v4.9.0`) and verified on hardware.
- **The `@runtime.module` / `@runtime.func` twin pattern** (`tilefoundry check --json`
  predicates per output, plus `differentiate` + `evaluator.evaluate` vs
  `torch.autograd.grad` for paired training modules) is the semantic correctness
  gate for kernel swaps.
