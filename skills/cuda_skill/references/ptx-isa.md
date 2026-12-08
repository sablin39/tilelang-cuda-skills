# PTX ISA 9.5 Local Reference Guide

Offline Markdown snapshot of the NVIDIA PTX ISA 9.5 specification in `ptx-docs/` (full index: [ptx-docs/INDEX.md](ptx-docs/INDEX.md); 9.5 feature list: [1.3-ptx-isa-version-9.5.md](ptx-docs/1-introduction/1.3-ptx-isa-version-9.5.md)). PTX 9.5 adds `.2pi` on `sin`/`cos`, `.alloc_class` on `tensormap.replace` plus `tensormap.query.alloc_class_large`, `trace.mark` and `.metadata_section`, `cp.async.bulk.wait_group.sync_restrict::proxy::async`, `fence.alias.sync_restrict::read.release.sys`, `%locality_domain_id`/`%locality_domain_supplemental_sm`, and `fabric.submit.commit_group`/`fabric.wait.sync_restrict::read`. Confirm that newer PTX 9.5 instructions or modifiers are supported by your active `nvcc` and driver toolchain before relying on them.

## Target Architecture and Feature-Suffix Matrix (`sm_90`, `sm_100`, `sm_103`, `sm_120`)

See [11.1.2 .target](ptx-docs/11-directives/11.1.2-ptx-module-directives-.target.md) for `.target` rules and Table 70 architecture families (`sm_10x` includes `sm_100f`, `sm_103f`, `sm_107f`; `sm_12x` includes `sm_120f`, `sm_121f`; `sm_101*` was renamed to `sm_110*`), and [5.1.7 Shared State Space](ptx-docs/5-state-spaces-types-and-variables/5.1.7-shared-state-space.md) for per-CTA static `.shared` caps.

### `.target` suffix semantics and forward-compatibility tradeoffs

- **Base (`sm_90`, `sm_100`, `sm_103`, `sm_120`)**: follows the onion-layer model; PTX is forward-compatible across later SM generations, but omits family/architecture-accelerated instructions (`wgmma`, `tcgen05`, `setmaxnreg`, block-scaled `mma.sync`) and caps statically allocated `.shared` at 48 KB per CTA.
- **Family-specific (`sm_100f`, `sm_103f`, `sm_120f`)**: forward-compatible only on later targets in the same architecture family (accepted by both `f`-targets and later `a`-targets in that family). Enables family-scoped features: core `tcgen05.*` and `.block16`/`.block32` scale aliases (`sm_100f+`), `tcgen05.ld.red` (`sm_103f+`), `setmaxnreg`, `.b8`/`.m16n8`/`.m16n16`/`.m8n16` `ldmatrix`/`stmatrix`, `clusterlaunchcontrol.try_cancel.multicast::cluster::all`, and `sm_120f` block-scaled `mma.sync` (excluding sparse `mxf4`/`mxf4nvf4`).
- **Architecture-accelerated (`sm_90a`, `sm_100a`, `sm_103a`, `sm_120a`)**: breaks the onion-layer model and runs only on that exact SM. Unlocks extended static `.shared` (228 KB or 100 KB) and chip-locked features (`wgmma` on `sm_90a`; `tcgen05.mma` `.kind::i8` and `.scale_vec::*` on `sm_100a`; `K=96`, absolute byte-address LD stride, and 96B TMA swizzle on `sm_103a`; `tcgen05.shift`, `tcgen05.mma` `.kind::mxf4`/`.kind::mxf4nvf4`, `cvt.rs`, and FP8/FP6/FP4 x4 SIMD ops on `sm_100a`/`sm_103a`; sparse `mxf4`/`mxf4nvf4` `mma.sp` on `sm_120a`).

### Hopper and Blackwell capability matrix

| Target (GPU family) | Static `.shared` (`a`-target) | Primary TensorCore MMA and accumulator space | Cluster, TMA, and scheduling primitives |
| --- | --- | --- | --- |
| **`sm_90` / `sm_90a`** (Hopper) | 228 KB | `wgmma.mma_async` (`sm_90a` only): 4-warp warpgroup, A in RF/SMEM, B in SMEM, D in RF | TMA `cp.async.bulk.tensor` (`.shared::cluster.global`/`.multicast::cluster` optimized on `sm_90a`), DSMEM `.shared::cluster`, `setmaxnreg` (`sm_90a`), `griddepcontrol` (`sm_90+`); no `tcgen05`, TMEM, or CLC |
| **`sm_100` / `sm_100f` / `sm_100a`** (Blackwell Datacenter B100/B200) | 228 KB | `tcgen05.mma` (`cta_group::1` and `cta_group::2`): A in TMEM/SMEM, B in SMEM, D in TMEM (128x512x32b/CTA) | TMA `.cta_group`, `.tile::gather4`/`.scatter4`, `.im2col::w`; `clusterlaunchcontrol.try_cancel`/`query_cancel` (`sm_100+`, `.multicast::cluster::all` on `sm_100f`/`a`); `griddepcontrol`; `setmaxnreg` (`sm_100f`/`a`) |
| **`sm_103` / `sm_103f` / `sm_103a`** (Blackwell Ultra B300/GB300) | 228 KB | `tcgen05.mma` (`cta_group::1`/`::2`) + 512-col TMEM (inherits `sm_100f`), plus `K=96` FP4 and `tcgen05.ld.red` | Inherits `sm_100f` TMA/CLC/PDL, plus `tensormap.replace` 96B swizzle (`sm_103a`) and `.b6p2x16` TMA store rules (`sm_103a`) |
| **`sm_120` / `sm_120f` / `sm_120a`** (Blackwell GeForce / RTX PRO) | 100 KB | Warp-level `mma.sync.aligned` (RF to RF): **NO `tcgen05`, NO TMEM, NO `cta_group::2`**, no `wgmma` | TMA `cp.async.bulk.tensor` (on `sm_120a`, `.shared::cluster.global` disallows sub-byte types and `.swizzle_atomicity`); `setmaxnreg` (`sm_120f`/`a`); CLC (`sm_120+`, multicast on `sm_120f`/`a`); `griddepcontrol` |

### Per-target instruction specifics and hard boundaries

- **`sm_90a` (Hopper)**:
  - `wgmma.mma_async` (and `.sp`) executes asynchronously across a 4-warp warpgroup (128 threads; A in RF or SMEM, B in SMEM, D in RF) with `wgmma.fence.sync.aligned`, `wgmma.commit_group.sync.aligned`, and `wgmma.wait_group.sync.aligned N`.
  - Pair with TMA `cp.async.bulk.tensor` (`.shared::cluster.global` and `.multicast::cluster` optimized on `sm_90a`), DSMEM `.shared::cluster`, `setmaxnreg.inc`/`.dec` (24..256 regs, step 8), and `griddepcontrol` (`sm_90+`).
- **`sm_100a` / `sm_100f` (Blackwell Datacenter B100/B200)**:
  - `tcgen05.mma` supports `.cta_group::1` and `.cta_group::2` (every `tcgen05` op in a kernel must use the same `.cta_group`), `.kind::f16`/`tf32`/`f8f6f4`/`mxf8f6f4.block_scale`/`mxf4`/`mxf4nvf4`/`i8`, and collector-buffer qualifiers (`.block16`/`.block32` on `sm_100f+`; `.scale_vec::1X`/`2X`/`4X` and `.kind::i8` on `sm_100a`).
  - TMEM lifecycle (`9.7.18.7`-`9.7.18.12`, 128 lanes x 512 cols x 32b per CTA): `tcgen05.alloc`/`dealloc`/`relinquish_alloc_permit` (32-col granularity, power-of-2 up to 512 cols, or any 32-col multiple with `.exclusive`; all allocated TMEM must be deallocated before exit), `tcgen05.ld`/`st` + `tcgen05.wait::ld`/`::st`, `tcgen05.cp`/`shift`, `tcgen05.fence::before_thread_sync`/`::after_thread_sync`, and `tcgen05.commit` (`.mbarrier::arrive::one`).
  - Scheduling and TMA: `clusterlaunchcontrol.try_cancel`/`query_cancel` (`sm_100+`, `.multicast::cluster::all` on `sm_100f`/`a`), `griddepcontrol`, TMA `.cta_group`/`.tile::gather4`/`.scatter4`/`.im2col::w`, and `cvt.rs` stochastic rounding (`sm_100a`).
- **`sm_103a` / `sm_103f` (Blackwell Ultra B300/GB300)**: inherits `sm_100f` and adds exact PTX 9.5 extensions:
  - `tcgen05.ld.red` (`sm_103f+`, TMEM load-reduce).
  - `tcgen05.mma` `K=96` for `.kind::mxf4` and `.kind::mxf4nvf4` (`sm_103a`; `9.7.18.2`).
  - SMEM matrix descriptor absolute byte-address leading-dimension stride mode (bit 52 = 1, `sm_103a`; `9.7.18.4`).
  - `tensormap.replace` `.swizzle_mode` value `4` (96B swizzle, `sm_103a`; `9.7.10.29`) and `cp.async.bulk.tensor` `.global.shared::cta` `.b6p2x16` constraints (48B or 96B `Box-Size[0]`, 16B global/stride alignment, first coord multiple of 64, `sm_103a`; `9.7.10.28`).
  - Shares `sm_100a`/`sm_103a` support for `tcgen05.shift`, `tcgen05.mma` `.kind::mxf4`/`.kind::mxf4nvf4`, `cvt.rs` stochastic rounding, `cvt` `.s2f6x2`, and FP8/FP6/FP4 x4 SIMD `add`/`sub`/`mul`/`fma` (`9.7.6.*`).
- **`sm_120a` / `sm_120f` (Blackwell GeForce / RTX PRO Workstation)**:
  - Hard architectural boundary: **NO `tcgen05`, NO TMEM, NO `cta_group::2`**, and no `wgmma`; static `.shared` caps at 100 KB (`sm_120a`).
  - Uses warp-level `mma.sync.aligned` with Blackwell block scaling (`9.7.16.3`, `9.7.16.5`): `m16n8k32` `.kind::mxf8f6f4.block_scale` (`.e4m3`/`.e5m2`/`.e3m2`/`.e2m3`/`.e2m1` with `.ue8m0`, `.scale_vec::1X`) and `m16n8k64` `.kind::mxf4`/`.kind::mxf4nvf4.block_scale` (`.e2m1` with `.ue8m0` `.scale_vec::2X`/`4X` or `.ue4m3` `.scale_vec::4X`) on `sm_120f`/`sm_120a` (sparse `mma.sp` with `mxf4`/`mxf4nvf4` requires `sm_120a`).
  - Supports extended `ldmatrix` (`.m16n16`/`.m8n16`, `.b8`, `.b8x16.b6x16_p32`, `.s8.s4`), `stmatrix` (`.m16n8`, `.b8`), `setmaxnreg`, CLC (`.multicast::cluster::all` on `sm_120f`/`a`), and TMA `cp.async.bulk.tensor` (on `sm_120a`, `.shared::cluster.global` disallows sub-byte types and `.swizzle_atomicity`).

## High-value PTX 9.5 chapters for Hopper and Blackwell kernels

| Topic | Directory / Section | Key files and instructions |
| --- | --- | --- |
| **Directives and `.target`** | `ptx-docs/11-directives/` (`11.1.2`, `11.2.1`, `11.8.*`) | [`.target`](ptx-docs/11-directives/11.1.2-ptx-module-directives-.target.md) (`sm_XX`/`f`/`a`, families), `.metadata_section`, `.reqnctapercluster`, `.explicitcluster`, `.maxclusterrank` |
| **State spaces, types, and tensors** | `ptx-docs/5-state-spaces-types-and-variables/` (`5.1.7`, `5.2.3`, `5.5.*`) | `.reg`, [`.shared::cta` / `.shared::cluster`](ptx-docs/5-state-spaces-types-and-variables/5.1.7-shared-state-space.md), `.global`, `.param`; alternate FP types (`bf16`, `e4m3`, `e5m2`, `e3m2`, `e2m3`, `e2m1`, `ue8m0`, `ue4m3`, `ue5m3`); sub-byte tensor types (`.b4x16_p64`, `.b6x16_p32`, `.b6p2x16`) |
| **Memory consistency and proxies** | `ptx-docs/8-memory-consistency-model/` (`8.6`, `8.8`-`8.9`), `9.7.15.4` | [Proxies](ptx-docs/8-memory-consistency-model/8.6-proxies.md) (generic, async, tensormap, fabric, readonly); `fence.proxy.async.shared::cta`, `fence.proxy.tensormap::generic`, `fence.alias.sync_restrict::read.release.sys`, `.acquire`/`.release` scopes |
| **Async copy and TMA (`sm_80` / `sm_90+`)** | `ptx-docs/9-instruction-set/` (`9.7.10.28`-`9.7.10.30`) | `cp.async.cg.shared.global`, [`cp.async.bulk.tensor`](ptx-docs/9-instruction-set/9.7.10.28-data-movement-and-conversion-instructions-asynchronous-copy.md) (load/store/multicast/im2col/gather4/scatter4), `cp.async.bulk.wait_group.sync_restrict::proxy::async`, `tensormap.replace` (`.alloc_class`), `tensormap.query.alloc_class_large` |
| **Barriers, `mbarrier`, PDL, and CLC** | `ptx-docs/9-instruction-set/` (`9.7.15.1`, `9.7.15.3`-`9.7.15.4`, `9.7.15.14`-`9.7.15.19`) | `bar.sync`/`barrier.sync`, `barrier.cluster`, `elect.sync`, [`mbarrier.init` / `arrive.expect_tx` / `try_wait.parity`](ptx-docs/9-instruction-set/9.7.15.16-parallel-synchronization-and-communication-instructions-mbarrier.md), `tensormap.cp_fenceproxy`, `griddepcontrol.launch_dependents`/`.wait`, `clusterlaunchcontrol.try_cancel`/`query_cancel` |
| **Warp-level MMA, `ldmatrix`, `stmatrix`** | `ptx-docs/9-instruction-set/` (`9.7.16.3`, `9.7.16.5`-`9.7.16.6`) | [`mma.sync.aligned`](ptx-docs/9-instruction-set/9.7.16.5-matrix-multiply-accumulate-operation-using-mma-instruction.md), `mma.sp`, `ldmatrix.sync.aligned`, `stmatrix.sync.aligned`, SM120 block-scaled `m16n8k32.kind::mxf8f6f4` and `m16n8k64.kind::mxf4nvf4` |
| **Hopper WGMMA (`sm_90a`) and `setmaxnreg`** | `ptx-docs/9-instruction-set/` (`9.7.17.*`, `9.7.21.5`) | [`wgmma.mma_async`](ptx-docs/9-instruction-set/9.7.17.5-asynchronous-warpgroup-level-matrix-multiply-accumulate-operation-using-wgmma.mma_async-instruction.md), `wgmma.mma_async.sp`, `wgmma.fence`, `wgmma.commit_group`, `wgmma.wait_group`, `setmaxnreg.inc`/`.dec` (`9.7.21.5`) |
| **Blackwell `tcgen05` and TMEM (`sm_100`/`103`)** | `ptx-docs/9-instruction-set/` (`9.7.18.1`-`9.7.18.12`) | [`tcgen05.mma`](ptx-docs/9-instruction-set/9.7.18.10-tensorcore-5th-generation-matrix-multiply-and-accumulate-operations.md) (`cta_group::1`/`::2`, `.kind::mxf8f6f4.block_scale`, `.kind::mxf4`, `.kind::mxf4nvf4`), `tcgen05.alloc`/`dealloc`/`relinquish_alloc_permit`, `ld`/`ld.red`/`st`/`wait`, `cp`/`shift`, `fence`, `commit` |
| **Timers and special registers** | `ptx-docs/10-special-registers/` | `%laneid` (`10.3`), `%warpid` (`10.4`), `%smid` (`10.8`), `%cluster_ctarank` (`10.16`), `%clock64` (`10.24`), [`%globaltimer`](ptx-docs/10-special-registers/10.28-special-registers-globaltimer-globaltimer_lo-globaltimer_hi.md) (`10.28`), `%locality_domain_id` (`10.36`), `%locality_domain_supplemental_sm` (`10.37`) |

## Fast lookup and inline PTX patterns

Search the local snapshot directly with `rg` from `skills/cuda_skill/references/`:

```bash
rg -n "tcgen05\.mma" ptx-docs/9-instruction-set/
rg -n "sm_103a|sm_120a" ptx-docs/9-instruction-set/
rg -n "cp\.async\.bulk\.tensor" ptx-docs/9-instruction-set/
rg -n "mbarrier\.try_wait" ptx-docs/9-instruction-set/
rg -n "kind::mxf4nvf4" ptx-docs/9-instruction-set/
```

### Inline PTX constraint and address reminders

- Constraint letters: `"r"` (`uint32_t` / `.u32` / `.b32`), `"l"` (`uint64_t` / `.u64` / `.b64`), `"h"` (`uint16_t`), `"f"` (`float`), `"d"` (`double`), `"n"` (compile-time immediate).
- Shared-memory PTX operands (`cp.async`, `mbarrier`, `ldmatrix`, `stmatrix`, `tcgen05.alloc`, `tcgen05.commit`) take the **32-bit shared-space offset** (`static_cast<uint32_t>(__cvta_generic_to_shared(ptr))`), not the 64-bit generic pointer.
- TMEM addresses (`taddr` in `tcgen05.*`) are 32-bit values packing `lane` in bits `[31:16]` and `col` in bits `[15:0]` (obtained from `tcgen05.alloc` via shared memory).
- Mark state-mutating synchronization, barrier, proxy-fence, and timer statements `asm volatile(... ::: "memory")` so `nvcc` does not hoist or eliminate them across memory operations.
- Inspect emitted PTX and final SASS for the target SM (swap `sm_100a` for `sm_90a`, `sm_103a`, `sm_120a`, or `sm_100f` as needed):

```bash
nvcc -std=c++17 --expt-relaxed-constexpr -O3 -lineinfo -arch=sm_100a -ptx kernel.cu -o kernel.ptx
cuobjdump --dump-sass kernel_binary > kernel.sass
```
