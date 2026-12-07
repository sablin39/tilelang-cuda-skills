---
name: torch-profiling-tilelang-programs
description: Inspect a PyTorch baseline with torch.compile graphs/code and torch.profiler before drafting a custom kernel, then compare TileLang and PyTorch timelines, forward/backward regions, and allocations. Use for baseline analysis and attribution; use do_bench for controlled latency comparisons.
---

# Profiling TileLang Workflows with PyTorch

Use `torch.profiler` to attribute CPU/GPU operator time, launch gaps, hidden copies, and CUDA allocator growth. Before writing a custom TileLang kernel, inspect the existing PyTorch eager and `torch.compile` baseline via [torch-compile-inspection.md](references/torch-compile-inspection.md) to identify what Inductor already fuses and which region, layout contract, or memory materialization motivates a custom kernel. Report final steady-state latency comparisons using uninstrumented [`do_bench`](../profiling-tilelang-programs/SKILL.md).

## Single-Operation Warmed Capture

Adapt [scripts/profile_template.py](scripts/profile_template.py) to validate correctness, warm both paths outside the profiler window, label regions with `record_function`, and export a Chrome/Perfetto trace:

```python
from pathlib import Path
import tempfile
import torch
from torch.profiler import ProfilerActivity, profile, record_function

for _ in range(10):
    custom_call()
    reference_call()
torch.cuda.synchronize()

with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    record_shapes=False,   # enable only when grouping ops by input shape
    with_stack=False,      # enable only for Python call-stack attribution or memory timelines
) as prof:
    for _ in range(20):
        with record_function("tilelang_op"):
            custom_call()
        with record_function("torch_ref"):
            reference_call()
    torch.cuda.synchronize()

print(prof.key_averages().table(sort_by="self_device_time_total", row_limit=20))
print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=20))
trace_path = Path(tempfile.gettempdir()) / "tilelang_profile_trace.json"
prof.export_chrome_trace(str(trace_path))  # write outside git worktrees; open at https://ui.perfetto.dev
```

## Multi-Step Training Capture (`schedule`)

For training loops or multi-layer models, skip cold steps and capture a bounded active window without inserting artificial per-op `torch.cuda.synchronize()` calls:

```python
from pathlib import Path
import tempfile
from torch.profiler import ProfilerActivity, profile, record_function, schedule

trace_dir = Path(tempfile.mkdtemp(prefix="torch_prof_"))
with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    schedule=schedule(wait=1, warmup=1, active=3, repeat=1),
    on_trace_ready=lambda p: p.export_chrome_trace(str(trace_dir / f"train_step_{p.step_num}.json")),
) as prof:
    for _ in range(5):
        with record_function("forward"):
            loss = model(x)
        with record_function("backward"):
            loss.backward()
        with record_function("optimizer"):
            opt.step()
            opt.zero_grad(set_to_none=True)
        prof.step()
```

## Reading `key_averages()` and Perfetto Timelines

| Column / attribute | Meaning |
| --- | --- |
| `Self CPU` (`self_cpu_time_total`) | Host dispatch/framework time excluding nested child operators (`us`) |
| `CPU total` (`cpu_time_total`) | Total host wall span of the range including children—**not** GPU execution duration |
| `Self CUDA` / `Self device` (`self_device_time_total`) | GPU execution time directly on that event excluding nested device events (`us`) |
| `CUDA total` / `Device total` (`device_time_total`) | Attributed GPU duration including child launches (`us`) |
| ` Number of Calls` (`count`) | Event invocations aggregated into the row |

### Critical Non-Additive Timing Rules

1. **Never sum parent annotations and child kernels**: a `record_function` range (and any matching `DeviceType.CUDA` annotation row) wraps the underlying GPU kernel(s) and describes the **same** device work. Count either the enclosing range or its leaf device kernels—never both.
2. **Never sum overlapped multi-stream kernels as wall latency**: when compute and NCCL/copy streams overlap, workflow latency is the critical-path elapsed span in Perfetto, not the sum of individual `self_device_time_total` rows. Note that Perfetto stream IDs are trace-local labels; do not assume a fixed integer is the default CUDA stream.
3. **Verify CUDA event presence**: if `self_device_time_total` is zero across GPU ops, CUPTI/CUDA profiling failed to attach—never divide `cpu_time_total` into FLOPs as GPU throughput.
4. **Keep raw traces out of git and bucket unattributed launches**: always export `.json` traces and `.pickle` allocator snapshots to `$TMPDIR` (`tempfile.gettempdir()` / `tempfile.mkdtemp()`), never inside a tracked repository worktree. When writing custom JSON trace parsers, expect Triton JIT kernels, CUDA driver launches (`cuLaunchKernel`), and stream-wait primitives to lack `cudaLaunchKernel` CPU correlation IDs—report an explicit `unattributed` device-time bucket rather than asserting zero unattributed kernels.

## Trace Symptom -> Next Action

| Trace symptom | Next check | Candidate action / experiment |
| --- | --- | --- |
| First call takes seconds; later calls are fast | Check JIT compile, `torch.compile`, cuBLAS init, or caching allocator growth | Separate cold-start cost; warm >= 10 steps before steady-state profiling |
| GPU stream has idle gaps while CPU thread is busy | Sort by `self_cpu_time_total`; inspect Python overhead or host `.item()` / `nonzero` syncs | Hoist metadata setup out of the loop, remove host syncs, or capture a CUDA graph |
| Chain of many short (< 10 us) dependent GPU launches | Inspect operator boundaries and `torch.compile` `ir_post_fusion.txt` | Fuse elementwise/reduction prologue or epilogue into the TileLang kernel |
| Unexpected `aten::copy_`, `aten::to`, or `contiguous` | Check tensor dtypes/strides and TileLang `kernel.get_host_source()` | Align layout/stride contracts across op boundaries or fuse cast into writeback |
| One TileLang device kernel dominates GPU time | Inspect `get_tir(...)`, `get_kernel_source()`, PTXAS spills, and `ncu` counters | Tune tiling, `num_stages`, swizzling, or WGMMA/TMA schedule via [profiling-and-globaltimer.md](../../cuda_skill/references/profiling-and-globaltimer.md) |
| Backward region dominated by prep or helper kernels | Check `grad.zero_()`, dtype casts, `contiguous()`, and saved-activation reloads | Fuse grad zeroing/casting or redesign saved intermediates ([testing-fwd-bwd-kernels](../testing-fwd-bwd-kernels/SKILL.md)) |
| Step-over-step CUDA memory climb or workspace spike | Capture CUDA allocator snapshot (`_record_memory_history`) | Free retained references, reuse workspace buffers, or avoid materializing `[B, H, S, S]` intermediates |

When one TileLang CUDA kernel dominates and needs intra-kernel warp phase breakdown, see [iket-profiling.md](../profiling-tilelang-programs/references/iket-profiling.md).

## CUDA Allocator History and Memory Timelines

Prefer PyTorch's low-overhead CUDA caching-allocator flight recorder to inspect tensor allocation lifetimes and peak spikes at `https://pytorch.org/memory_viz` (note: tracks PyTorch's caching allocator only, excluding raw driver/`cudaMalloc` allocations):

```python
from pathlib import Path
import tempfile

torch.cuda.memory._record_memory_history(max_entries=100_000)
try:
    train_or_forward_step()
    torch.cuda.synchronize()
    torch.cuda.memory._dump_snapshot(str(Path(tempfile.gettempdir()) / "memory_snapshot.pickle"))
finally:
    torch.cuda.memory._record_memory_history(enabled=None)
```

When correlating allocations directly with `torch.profiler` operator ranges (`export_memory_timeline`), all three flags (`profile_memory=True, record_shapes=True, with_stack=True`) must be enabled together:

```python
with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    profile_memory=True,
    record_shapes=True,
    with_stack=True,
) as prof:
    forward_pass()
    torch.cuda.synchronize()
prof.export_memory_timeline(str(Path(tempfile.gettempdir()) / "memory_timeline.json"), device="cuda:0")
```

When participating in [tilelang-optimization-loop](../../tilelang-optimization-loop/SKILL.md), record findings using [stage-handoff.md](../../tilelang-optimization-loop/references/stage-handoff.md).
