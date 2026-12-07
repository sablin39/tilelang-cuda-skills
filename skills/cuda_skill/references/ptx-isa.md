# PTX ISA 9.1 Local Reference Guide

Offline Markdown snapshot of the NVIDIA PTX ISA 9.1 specification located in `ptx-docs/` (full table of contents: [ptx-docs/INDEX.md](ptx-docs/INDEX.md)). Confirm that newer PTX 9.1 instructions or modifiers exist in your active `nvcc` / driver toolchain before relying on them.

## High-value PTX chapters for Hopper & Blackwell kernels

| Topic | Directory / Section | Key files & instructions |
| --- | --- | --- |
| **State spaces & types** | `ptx-docs/5-state-spaces-types-and-variables/` | `.reg`, `.shared::cta`, `.shared::cluster`, `.global`, `.param`, sub-byte FP4/FP6/FP8 (`e4m3`, `e5m2`, `e2m1`, `ue8m0`) |
| **Memory consistency & proxies** | `ptx-docs/8-memory-consistency-model/` | Async proxy fences (`fence.proxy.async.shared::cta`, `fence.proxy.tensormap`), `.acquire` / `.release` scopes |
| **Async copy & TMA (`sm_80` / `sm_90+`)** | `ptx-docs/9-instruction-set/` (`9.7.9.24`–`9.7.9.25`) | `cp.async.cg.shared.global`, `cp.async.bulk.tensor` (TMA load/store/multicast/im2col) |
| **Barriers & `mbarrier` (`sm_80` / `sm_90+`)** | `ptx-docs/9-instruction-set/` (`9.7.12.*`) | `bar.sync`, named barriers (`barrier.sync`), `mbarrier.init` / `arrive.expect_tx` / `try_wait.parity`, cluster barriers |
| **Warp-level MMA & `ldmatrix` (`sm_80` / `sm_120`)** | `ptx-docs/9-instruction-set/` (`9.7.14.*`) | `mma.sync.aligned`, `ldmatrix.sync.aligned`, `stmatrix.sync.aligned`, SM120 block-scaled `m16n8k64.kind::mxf4nvf4` |
| **Hopper WGMMA (`sm_90a`)** | `ptx-docs/9-instruction-set/` (`9.7.15.*`) | `wgmma.mma_async`, `wgmma.fence`, `wgmma.commit_group`, `wgmma.wait_group`, `setmaxnreg.inc` / `.dec` |
| **Blackwell `tcgen05` & TMEM (`sm_100a`)** | `ptx-docs/9-instruction-set/` (`9.7.16.*`) | `tcgen05.mma` (`cta_group::1`/`::2`, `kind::mxf8f6f4.block_scale`), `tcgen05.alloc` / `dealloc` / `ld` / `st` / `cp` |
| **Cluster Launch Control & PDL (`sm_90+` / `sm_100+`)** | `ptx-docs/9-instruction-set/` | `clusterlaunchcontrol.try_cancel` / `query_cancel`, `griddepcontrol.launch_dependents` / `wait` |
| **Timers & hardware IDs** | `ptx-docs/10-special-registers/` | `%globaltimer` (`10.28`), `%clock64` (`10.24`), `%smid` (`10.8`), `%warpid` (`10.4`), `%laneid` (`10.3`), `%cluster_ctarank` (`10.16`) |

## Fast lookup and inline PTX patterns

Search the local snapshot directly with `rg` from `skills/cuda_skill/references/`:

```bash
rg -n "tcgen05\.mma" ptx-docs/9-instruction-set/
rg -n "cp\.async\.bulk\.tensor" ptx-docs/9-instruction-set/
rg -n "mbarrier\.try_wait" ptx-docs/9-instruction-set/
```

### Inline PTX constraint reminders

- Constraint letters: `"r"` (`uint32_t` / `.u32` / `.b32`), `"l"` (`uint64_t` / `.u64` / `.b64`), `"h"` (`uint16_t`), `"f"` (`float`), `"d"` (`double`), `"n"` (compile-time immediate).
- Shared-memory PTX addresses (`cp.async`, `mbarrier`, `ldmatrix`, `tcgen05`) take the **32-bit shared-space offset** (`static_cast<uint32_t>(__cvta_generic_to_shared(ptr))`), **not** the 64-bit generic pointer!
- Mark state-mutating synchronization, barrier, and timer statements `asm volatile(... ::: "memory")` so `nvcc` does not hoist or DCE them across memory operations.
- Inspect emitted PTX and final SASS with:

```bash
nvcc -std=c++17 --expt-relaxed-constexpr -O3 -lineinfo -arch=sm_90a -ptx kernel.cu -o kernel.ptx
cuobjdump --dump-sass kernel_binary > kernel.sass
```
