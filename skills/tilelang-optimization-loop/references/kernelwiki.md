# KernelWiki Interface for Hopper and Blackwell Kernel Work

Use the standalone `KernelWiki` skill (installed beside this suite's skills at `<skills_dir>/KernelWiki` from `skills/external.json`) whenever a [TileFoundry HIR](../../designing-with-tilefoundry/SKILL.md) co-design cut, a [TileLang](../../writing-tilelang-kernels/SKILL.md) schedule, or a [pinned CuTe / CUTLASS C++](../../cuda/SKILL.md) kernel needs Hopper (`sm_90a`) or Blackwell (`sm_100a`) hardware details or verbatim upstream implementation references (CUTLASS, FlashAttention-4, DeepGEMM, FlashMLA, TileLang, vLLM, SGLang).

## Querying the installed corpus

Read `KernelWiki/SKILL.md` first if unfamiliar with its flags. Its scripts are self-contained (`python3`, no extra pip dependencies required):

```bash
KW=.agents/skills/KernelWiki   # or ~/.agents/skills/KernelWiki in global installs
# Natural-language or tag/architecture search:
python3 "$KW/scripts/query.py" "warp specialized dual gemm" --architecture sm100 --limit 5 --compact
python3 "$KW/scripts/query.py" --tag tcgen05 --type technique --compact
python3 "$KW/scripts/query.py" --repo cutlass --limit 10 --compact

# Fetch a page and follow its cited upstream PR/doc sources:
python3 "$KW/scripts/get_page.py" kernel-flash-attention-4 --follow-sources

# Regex search for an emitted PTX/CuTe symbol:
python3 "$KW/scripts/grep_wiki.py" "tcgen05\.mma" --only wiki
```

If `KernelWiki` was skipped during installation (`--no-fetch`), run `tilelang-cuda-skills skills install --dest .agents/skills --force` (or clone `https://github.com/mit-han-lab/KernelWiki.git` at the pinned revision in `skills/external.json`).

## Connecting Wiki evidence to local lowering and measurements

1. **During HIR co-design**: Query hardware constraints (`wgmma` vs `tcgen05` tile shapes, TMEM column limits, 2-CTA cluster multicast requirements, block-scaled E8M0/UE4M3 scale layouts) before finalizing `@module` fusion boundaries or saved-state formats.
2. **During TileLang or CuTe C++ implementation**:
   - Check version compatibility! When adapting a CUTLASS C++ snippet to your active `NVIDIA/cutlass` headers (`CUTLASS_ROOT` or `ensure_cutlass_includes()`, default `v4.9.0`) or a TileLang PR snippet to `v0.1.16`, confirm the exact header/function signature locally rather than assuming identical helper names across releases.
   - Verify that the intended hardware mechanism actually materialized in generated code (`get_kernel_source()`, `-Xptxas -v`, `cuobjdump --dump-sass`) via [compiler-tools.md](../../debugging-tilelang-programs/references/compiler-tools.md) or [cute-cutlass-cpp.md](../../cuda/references/cute-cutlass-cpp.md).
3. **During profiling**: Treat Wiki speed-of-light tables and PR numbers as leads for their stated SKU/shape, never as calibrated constants for your device. Confirm hypotheses with [IKET](../../profiling-tilelang-programs/references/iket-profiling.md) or [`%globaltimer` / `ncu`](../../cuda/references/profiling-and-globaltimer.md) and uninstrumented benchmarks.

Record the `KernelWiki` revision (`cat "$KW/REVISION"` or `git -C "$KW" rev-parse HEAD`), `page_id`, and upstream `source_locator` in your experiment record ([experiment-record.md](experiment-record.md)).
