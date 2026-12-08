# PTX ISA 9.5 Local Reference Guide

Offline Markdown snapshot of the NVIDIA PTX ISA 9.5 specification in `ptx-docs/` (full index: [ptx-docs/INDEX.md](ptx-docs/INDEX.md); 9.5 feature list: [1.3-ptx-isa-version-9.5.md](ptx-docs/1-introduction/1.3-ptx-isa-version-9.5.md)). PTX 9.5 adds `.2pi` on `sin`/`cos`, `.alloc_class` on `tensormap.replace` plus `tensormap.query.alloc_class_large`, `trace.mark` and `.metadata_section`, `cp.async.bulk.wait_group.sync_restrict::proxy::async`, `fence.alias.sync_restrict::read.release.sys`, `%locality_domain_id`/`%locality_domain_supplemental_sm`, and `fabric.submit.commit_group`/`fabric.wait.sync_restrict::read`. Confirm that newer PTX 9.5 instructions or modifiers are supported by your active `nvcc` and driver toolchain before relying on them.

## Target Architecture and Feature-Suffix Matrix (`sm_90`, `sm_100`, `sm_103`, `sm_120`)

See [11.1.2 .target](ptx-docs/11-directives/11.1.2-ptx-module-directives-.target.md) for `.target` rules and Table 70 architecture families (`sm_10x` includes `sm_100f`, `sm_103f`, `sm_107f`; `sm_12x` includes `sm_120f`, `sm_121f`; `sm_101*` was renamed to `sm_110*`), and [5.1.7 Shared State Space](ptx-docs/5-state-spaces-types-and-variables/5.1.7-shared-state-space.md) for per-CTA static `.shared` caps.

### `.target` suffix semantics and forward-compatibility tradeoffs

- **Base (`sm_90`, `sm_100`, `sm_103`, `sm_120`)**: follows the onion-layer model; baseline **PTX** is forward-compatible across later SM generations, omits family/architecture-accelerated instructions (`wgmma`, `tcgen05`, `setmaxnreg`, block-scaled `mma.sync`), and caps statically allocated `.shared` at 48 KiB per CTA.
- **Family-specific (`sm_100f`, `sm_103f`, `sm_120f`)**: forward-compatible only on later targets in the same architecture family (accepted by both `f`-targets and later `a`-targets in that family), while still capping static `.shared` at 48 KiB in PTX. Enables family-scoped features: core `tcgen05.*` including dense `.kind::mxf4`/`.kind::mxf8f6f4` (with `.block32`) and `.kind::mxf4nvf4` (with `.block16`/`.block32`), `.kind::f8f6f4`/`.kind::f16`/`.kind::tf32`, and A-matrix collector controls `.collector::a::*` (`sm_100f+`; B-matrix `.collector::b::*` requires `sm_107f+`, and sparse `tcgen05.mma.sp` `.kind::mxf4`/`.kind::mxf4nvf4` requires `sm_100a`/`sm_103a`), `tcgen05.ld.red` (`sm_103f+`), `setmaxnreg`, `.b8`/`.m16n8`/`.m16n16`/`.m8n16` `ldmatrix`/`stmatrix`, `clusterlaunchcontrol.try_cancel.multicast::cluster::all` (`sm_100f+`, `sm_120f+`), and `sm_120f` block-scaled `mma.sync` (excluding sparse `mma.sp` `mxf4`/`mxf4nvf4`).
- **Architecture-accelerated (`sm_90a`, `sm_100a`, `sm_103a`, `sm_120a`)**: breaks the onion-layer model and runs only on that exact SM. Unlocks extended PTX static `.shared` (228 KiB on `sm_90a`/`100a`/`103a` or 100 KiB on `sm_120a`) and chip-locked features (`wgmma` on `sm_90a`; `tcgen05.mma` `.kind::i8` and `.scale_vec::*` scale qualifiers on `sm_100a`; `K=96` FP4, absolute byte-address LD stride, 96B TMA swizzle, and relaxed `.b6p2x16` TMA stores on `sm_103a`; `tcgen05.shift`, **sparse** `tcgen05.mma.sp` `.kind::mxf4`/`.kind::mxf4nvf4`, `cvt.rs`, and FP8/FP6/FP4 x4 SIMD ops on `sm_100a`/`sm_103a`; sparse `mxf4`/`mxf4nvf4` `mma.sp` on `sm_120a`).

### Hopper and Blackwell capability matrix

| Target (GPU family) | Static `.shared` (`a`-target) | Primary TensorCore MMA and accumulator space | Cluster, TMA, and scheduling primitives |
| --- | --- | --- | --- |
| **`sm_90` / `sm_90a`** (Hopper) | 228 KB | `wgmma.mma_async` (`sm_90a` only): 4-warp warpgroup, A in RF/SMEM, B in SMEM, D in RF | TMA `cp.async.bulk.tensor` (`.shared::cluster.global`/`.multicast::cluster` optimized on `sm_90a`), DSMEM `.shared::cluster`, `setmaxnreg` (`sm_90a`), `griddepcontrol` (`sm_90+`); no `tcgen05`, TMEM, or CLC |
| **`sm_100` / `sm_100f` / `sm_100a`** (Blackwell Datacenter B100/B200) | 228 KB | `tcgen05.mma` (`cta_group::1` and `cta_group::2`): A in TMEM/SMEM, B in SMEM, D in TMEM (128x512x32b/CTA) | TMA `.cta_group`, `.tile::gather4`/`.scatter4`, `.im2col::w`; `clusterlaunchcontrol.try_cancel`/`query_cancel` (`sm_100+`, `.multicast::cluster::all` on `sm_100f`/`a`); `griddepcontrol`; `setmaxnreg` (`sm_100f`/`a`) |
| **`sm_103` / `sm_103f` / `sm_103a`** (Blackwell Ultra B300/GB300) | 228 KiB | `tcgen05.mma` (`cta_group::1`/`::2`) + 512-col TMEM (inherits `sm_100f` incl. dense FP4; no `sm_100a` `.kind::i8`), plus `K=96` FP4 (`sm_103a`) and `tcgen05.ld.red` (`sm_103f+`) | Inherits `sm_100f` TMA/CLC/PDL; adds separate `tensormap.replace` 96B swizzle (`sm_103a`, excludes `.b4x16_p64`/`.b6x16_p32`/`.b6p2x16`) and relaxed `.b6p2x16` TMA store rules (`sm_103a`) |
| **`sm_120` / `sm_120f` / `sm_120a`** (Blackwell GeForce / RTX PRO) | 100 KiB | Warp-level `mma.sync.aligned` (RF to RF): **NO `tcgen05`, NO TMEM, NO `.cta_group`**, no `wgmma` | TMA `cp.async.bulk.tensor` (PTX advises against `.multicast::cluster` outside `sm_90a`/`100f`/`100a`/`103f`/`103a`; on `sm_120a`, `.shared::cluster.global` forbids sub-byte types and `.swizzle_atomicity`); `setmaxnreg` (`sm_120f`/`a`); CLC (`sm_120+`, `.multicast::cluster::all` on `sm_120f`/`a`); `griddepcontrol` |

### Per-target instruction specifics and hard boundaries

- **`sm_90a` (Hopper)**:
  - `wgmma.mma_async` (and `.sp`) executes asynchronously across a 4-warp warpgroup (128 threads; A in RF or SMEM, B in SMEM, D in RF) with `wgmma.fence.sync.aligned`, `wgmma.commit_group.sync.aligned`, and `wgmma.wait_group.sync.aligned N`.
  - Pair with TMA `cp.async.bulk.tensor` (`.shared::cluster.global` and `.multicast::cluster` optimized on `sm_90a`), DSMEM `.shared::cluster`, `setmaxnreg.inc`/`.dec` (24..256 regs, step 8), and `griddepcontrol` (`sm_90+`).
- **`sm_100a` / `sm_100f` (Blackwell Datacenter B100/B200)**:
  - `tcgen05.mma` supports `.cta_group::1` and `.cta_group::2` (every `tcgen05` op in a kernel must use the same `.cta_group`), A-matrix collector controls `.collector::a::*` (`sm_100f+`; `.collector::b::*` is `sm_107f+`), dense `.kind::f16`/`tf32`/`f8f6f4`, dense `.kind::mxf8f6f4.block_scale`/`.kind::mxf4.block_scale` (`.block32` scale qualifier), and dense `.kind::mxf4nvf4.block_scale` (`.block16`/`.block32` scale qualifiers) on `sm_100f+`, plus chip-specific `.kind::i8`, `.scale_vec::1X`/`2X`/`4X` scale qualifiers, and sparse `tcgen05.mma.sp` `.kind::mxf4`/`.kind::mxf4nvf4` on `sm_100a`.
  - TMEM lifecycle (`9.7.18.7`-`9.7.18.12`, 128 lanes x 512 cols x 32b per CTA): `tcgen05.alloc`/`dealloc`/`relinquish_alloc_permit` (32-col granularity, power-of-2 up to 512 cols, or any 32-col multiple with `.exclusive`; all allocated TMEM must be deallocated before exit), `tcgen05.ld`/`st` + `tcgen05.wait::ld`/`::st`, `tcgen05.cp`/`shift`, `tcgen05.fence::before_thread_sync`/`::after_thread_sync`, and `tcgen05.commit` (`.mbarrier::arrive::one`).
  - Scheduling and TMA: `clusterlaunchcontrol.try_cancel`/`query_cancel` (`sm_100+`, `.multicast::cluster::all` on `sm_100f`/`a`), `griddepcontrol`, TMA `.cta_group`/`.tile::gather4`/`.scatter4`/`.im2col::w`, and `cvt.rs` stochastic rounding (`sm_100a`).
- **`sm_103a` / `sm_103f` (Blackwell Ultra B300/GB300)**: inherits `sm_100f` (including dense `tcgen05.mma` `.kind::mxf4` [`.block32`] and `.kind::mxf4nvf4` [`.block16`/`.block32`], while excluding `sm_100a`-only `.kind::i8` and `.scale_vec::*`) and supports the PTX 8.8+ features covered by the PTX 9.5 snapshot:
  - `tcgen05.ld.red` (`sm_103f+`, TMEM load-reduce).
  - `tcgen05.mma` `K=96` for `.kind::mxf4` and `.kind::mxf4nvf4` (`sm_103a`; `9.7.18.2`).
  - SMEM matrix descriptor absolute byte-address leading-dimension stride mode (bit 52 = 1, `sm_103a`; `9.7.18.4`).
  - `tensormap.replace` `.swizzle_mode` value `4` (96B swizzle with 16B atomicity, no interleave, `Box-Size[0] <= 96B`, `sm_103a`; `9.7.10.29` / `9.7.10.28`), which **excludes** `.b4x16_p64`, `.b6x16_p32`, and `.b6p2x16` (unpadded `.b4x16` is not in that exclusion list).
  - Relaxed `cp.async.bulk.tensor` `.global.shared::cta` `.b6p2x16` store constraints on `sm_103a` (`9.7.10.28`): `.b6p2x16` stores already exist on `sm_100f` (requiring `Box-Size[0] == 96B`, `Tensor-Size[0]` multiple of 96B, 32B base/stride alignment, first coord multiple of 128), and `sm_103a` relaxes them to `Box-Size[0]` of `48B` or `96B`, `Tensor-Size[0]` multiple of `48B`, `16B` base/stride alignment, and first coord multiple of `64` (with `NONE`, `128B` [except 32B-flip-8B], or `64B` [16B atomicity] swizzle; note the host `CU_TENSOR_MAP_DATA_TYPE_16U6_ALIGN16B` encoder documents 32B alignment and `boxDim[0] == 128`).
  - Shares `sm_100a`/`sm_103a` support for `tcgen05.shift`, sparse `tcgen05.mma.sp` `.kind::mxf4`/`.kind::mxf4nvf4`, `cvt.rs` stochastic rounding, `cvt` `.s2f6x2`, and FP8/FP6/FP4 x4 SIMD `add`/`sub`/`mul`/`fma` (`9.7.6.*`).
- **`sm_120a` / `sm_120f` (Blackwell GeForce / RTX PRO Workstation)**:
  - Hard architectural boundary: **NO `tcgen05`, NO TMEM, NO `.cta_group` qualifier**, and no `wgmma`; PTX static `.shared` caps at 100 KiB on `sm_120a` (48 KiB static on `sm_120f`/`sm_120`; 99 KiB CUDA per-block opt-in max).
  - Uses warp-level `mma.sync.aligned` (`9.7.16.3` Table 45, `9.7.16.5`) on `sm_120f`/`sm_120a`:
    - `m16n8k32` `.kind::f8f6f4` (unscaled `.e4m3`/`.e5m2`/`.e3m2`/`.e2m3`/`.e2m1`).
    - `m16n8k32` `.kind::mxf8f6f4.block_scale` (`.e4m3`/`.e5m2`/`.e3m2`/`.e2m3`/`.e2m1` with `.ue8m0`, `.scale_vec::1X`).
    - `m16n8k64` dense `.kind::mxf4.block_scale` (`.e2m1` with `.ue8m0`, `.scale_vec::2X` only).
    - `m16n8k64` dense `.kind::mxf4nvf4.block_scale` (`.e2m1` with `.ue8m0` at `.scale_vec::2X` or `4X`, or `.ue4m3` at `.scale_vec::4X`).
    - Sparse `mma.sp` with `.kind::mxf4` or `.kind::mxf4nvf4` requires `sm_120a`.
  - Supports extended `ldmatrix` (`.m16n16`/`.m8n16`, `.b8`, `.b8x16.b6x16_p32`, `.s8.s4`), `stmatrix` (`.m16n8`, `.b8`), `setmaxnreg`, CLC (`sm_120+`, `.multicast::cluster::all` on `sm_120f`/`a`), and TMA `cp.async.bulk.tensor` (PTX advises against `.multicast::cluster` outside `sm_90a`/`100f`/`100a`/`103f`/`103a`, and on `sm_120a` `.shared::cluster.global` forbids sub-byte types and `.swizzle_atomicity`).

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
- **State space vs address-register width**: when the instruction explicitly names `.shared::cta` / `.shared::cluster`, CuTe passes a **32-bit shared-space offset** (`static_cast<uint32_t>(__cvta_generic_to_shared(ptr))` with `"r"`, e.g. `cute::cast_smem_ptr_to_uint`), which is the standard idiom for `cp.async` (whose destination must be in `.shared` state space), `mbarrier`, `tcgen05.alloc.shared::cta`, and `tcgen05.commit`. In general PTX (`6.4.1`), `.shared` address operands (including `cp.async` and `.shared::cta` `ldmatrix`/`stmatrix`) accept either 32-bit (`"r"`) or 64-bit (`"l"`) address registers, and omitting `.shared::cta` on instructions like `ldmatrix` or `tcgen05.alloc` selects generic addressing (which requires a 64-bit generic pointer). Match the register constraint (`"r"` vs `"l"`) and pointer conversion to the state-space qualifier spelled in the instruction.
- TMEM addresses (`taddr` in `tcgen05.*`) are 32-bit values packing `lane` in bits `[31:16]` and `col` in bits `[15:0]` (obtained from `tcgen05.alloc` via shared memory).
- Mark state-mutating synchronization, barrier, proxy-fence, and timer statements `asm volatile(... ::: "memory")` so `nvcc` does not hoist or eliminate them across memory operations.
- Inspect emitted PTX and final SASS for the target SM (swap `sm_100a` for `sm_90a`, `sm_103a`, `sm_120a`, or `sm_100f` as needed):

```bash
nvcc -std=c++17 --expt-relaxed-constexpr -O3 -lineinfo -arch=sm_100a -ptx kernel.cu -o kernel.ptx
cuobjdump --dump-sass kernel_binary > kernel.sass
```
