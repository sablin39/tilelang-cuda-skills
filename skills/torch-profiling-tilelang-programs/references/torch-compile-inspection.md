# Inspecting a PyTorch Baseline with `torch.compile`

Before drafting a custom TileLang kernel, validate both eager PyTorch and `torch.compile(backend="inductor")` on representative shapes. Keep eager execution as the numerical reference, and inspect Inductor's graphs and generated code so your TileLang kernel targets real unfused traffic or suboptimal schedules rather than work Inductor already fuses.

## 1. Validate and Warm Both Baselines

```python
import torch

compiled_fn = torch.compile(eager_fn, backend="inductor")
ref_out = eager_fn(*args)
comp_out = compiled_fn(*args)  # triggers forward compilation
torch.testing.assert_close(comp_out, ref_out, rtol=rtol, atol=atol)

for _ in range(10):
    eager_fn(*args)
    compiled_fn(*args)
torch.cuda.synchronize()
```

- Record `backend`, `mode`, `fullgraph`, and `dynamic` settings; do not alter `fullgraph=True` or silence graph breaks if they are part of the user's contract.
- Clone mutable inputs and reset RNG state between paths when ops mutate tensors in place or use dropout.
- **Training / differentiable ops**: run and warm `.backward(grad_out)` explicitly—AOTAutograd compiles the backward graph lazily on its first backward execution.

## 2. Dump Graphs, Fusion Decisions, and Generated Code

Run in a fresh process with a dedicated `TORCHINDUCTOR_CACHE_DIR` so cache hits do not skip artifact emission (never delete a shared user cache):

```bash
TORCHINDUCTOR_CACHE_DIR=/tmp/inductor-inspect-cache \
  TORCH_LOGS="+graph_breaks,aot_graphs,inductor,output_code,guards" \
  TORCH_COMPILE_DEBUG=1 TORCH_COMPILE_DEBUG_DIR=/tmp/baseline-debug \
  python inspect_baseline.py 2> /tmp/baseline-compile.log
```

Use `TORCHINDUCTOR_COMPILE_THREADS=4` on shared hosts to cap compile workers, and run `TORCH_LOGS=help python -c "import torch"` to list log components available in the installed PyTorch build.

| Artifact / log section | What to extract for kernel design |
| --- | --- |
| `graph_breaks` | Python/host fallbacks splitting execution into separate compiled regions |
| `aot_graphs` (`fw_graph`, `bw_graph`) | Joint forward/backward primal decompositions, saved-for-backward tensors, and dtype promotions |
| `fx_graph_transformed.py` / `fx_graph_runnable.py` | Post-decomposition ATen ops and standalone runnable FX reproducer |
| `ir_pre_fusion.txt` vs. `ir_post_fusion.txt` | Which pointwise/reduction buffers Inductor fused vs. materialized to global DRAM |
| `output_code.py` | Actual Triton kernels and `extern_kernels` (cuBLAS/cuDNN) calls, grid/tile launch configs, and scratch allocations |
| `guards` (and `TORCH_LOGS="guards,recompiles"`) | Static shape, stride-order, alignment, and scalar specialization assumptions |

## 3. Correlate Artifacts with Timeline and `do_bench`

1. **Attribute kernels per path**: wrap `eager_fn(*args)` and `compiled_fn(*args)` in distinct `record_function("baseline.eager")` and `record_function("baseline.compiled")` blocks using the [warmed `torch.profiler` recipe](../SKILL.md) (with `TORCH_LOGS` and `TORCH_COMPILE_DEBUG` unset). Map the dominant GPU kernels in `baseline.compiled` directly to `output_code.py` functions:

```python
from torch.profiler import ProfilerActivity, profile, record_function
from tilelang.profiler import do_bench

# Run WITHOUT TORCH_LOGS / TORCH_COMPILE_DEBUG after warming both callables:
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    for _ in range(10):
        with record_function("baseline.eager"):
            eager_fn(*args)
        with record_function("baseline.compiled"):
            compiled_fn(*args)
    torch.cuda.synchronize()

print(prof.key_averages().table(sort_by="self_device_time_total", row_limit=20))
eager_ms = do_bench(lambda: eager_fn(*args), backend="event", return_mode="median")
comp_ms  = do_bench(lambda: compiled_fn(*args), backend="event", return_mode="median")
print(f"eager: {eager_ms:.3f} ms | torch.compile: {comp_ms:.3f} ms ({eager_ms / comp_ms:.2f}x)")
```
2. **Benchmark cleanly**: measure uninstrumented median latency for both `eager_fn` and `compiled_fn` with [`do_bench(..., return_mode="median")`](../../profiling-tilelang-programs/SKILL.md) so speedups are reported against **both** eager PyTorch and `torch.compile`.
3. **Define the TileLang kernel contract**:
   - Exact operator subgraph boundary to replace (and whether backward must be custom too).
   - Required input/output shapes, strides, accumulation dtypes, and saved-tensor contract.
   - Specific bottleneck observed in `compiled_fn` (e.g., unfused `[B, H, S, S]` materialization, extra layout transpose, split reduction launches, or suboptimal tile/MMA schedule).

If `torch.compile` fails on the baseline, record the exact compiler error, keep the validated eager baseline as the reference, and proceed from eager `torch.profiler` attribution.
