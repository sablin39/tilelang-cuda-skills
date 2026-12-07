# KernelWiki Interface for Hopper and Blackwell Kernel Work

Use the standalone `KernelWiki` skill (`~/.agents/skills/KernelWiki`, or linked under `.agents/skills/KernelWiki` in project installs) whenever a [TileFoundry HIR](../../designing-with-tilefoundry/SKILL.md) co-design cut, a [TileLang](../../tilelang/writing-tilelang-kernels/SKILL.md) schedule, or a [pinned CuTe / CUTLASS C++](../../cuda_skill/SKILL.md) kernel needs Hopper (`sm_90a`) or Blackwell (`sm_100a`) hardware details or verbatim upstream implementation references (CUTLASS, FlashAttention-4, DeepGEMM, FlashMLA, TileLang, vLLM, SGLang).

## Querying the installed corpus

Read `KernelWiki/SKILL.md` first if unfamiliar with its flags. Its scripts are self-contained (`python3`, no extra pip dependencies required):

```bash
KW=~/.agents/skills/KernelWiki
# Natural-language or tag/architecture search:
python3 "$KW/scripts/query.py" "warp specialized dual gemm" --architecture sm100 --limit 5 --compact
python3 "$KW/scripts/query.py" --tag tcgen05 --type technique --compact
python3 "$KW/scripts/query.py" --repo cutlass --limit 10 --compact

# Fetch a page and follow its cited upstream PR/doc sources:
python3 "$KW/scripts/get_page.py" kernel-flash-attention-4 --follow-sources

# Regex search for an emitted PTX/CuTe symbol:
python3 "$KW/scripts/grep_wiki.py" "tcgen05\.mma" --only wiki
```

If `KernelWiki` is missing on a fresh machine, clone it directly (`git clone --depth 1 https://github.com/mit-han-lab/KernelWiki.git ~/.agents/skills/KernelWiki`).

## Connecting Wiki evidence to local lowering and measurements

1. **During HIR co-design**: Query hardware constraints (`wgmma` vs `tcgen05` tile shapes, TMEM column limits, 2-CTA cluster multicast requirements, block-scaled E8M0/UE4M3 scale layouts) before finalizing `@module` fusion boundaries or saved-state formats.
2. **During TileLang or CuTe C++ implementation**:
   - Check version compatibility! When adapting a CUTLASS C++ snippet to `external/TileFoundry/third_party/cutlass/include` or a TileLang PR snippet to `v0.1.16`, confirm the exact header/function signature locally rather than assuming identical helper names across releases.
   - Verify that the intended hardware mechanism actually materialized in generated code (`get_kernel_source()`, `-Xptxas -v`, `cuobjdump --dump-sass`) via [compiler-tools.md](../../tilelang/debugging-tilelang-programs/references/compiler-tools.md) or [cute-cutlass-cpp.md](../../cuda_skill/references/cute-cutlass-cpp.md).
3. **During profiling**: Treat Wiki speed-of-light tables and PR numbers as leads for their stated SKU/shape, never as calibrated constants for your device. Confirm hypotheses with [IKET](../../tilelang/profiling-tilelang-programs/references/iket-profiling.md) or [`%globaltimer` / `ncu`](../../cuda_skill/references/profiling-and-globaltimer.md) and uninstrumented benchmarks.

Record the queried `KernelWiki` revision (`git -C "$KW" rev-parse HEAD`), `page_id`, and upstream `source_locator` in your experiment record ([experiment-record.md](experiment-record.md)).
