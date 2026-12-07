# Inspecting TIR, Lowering Passes, Layouts, and Generated Source

## Bundled TVM Namespaces (`tvm.tirx` and `tvm.s_tir`)

TileLang's bundled TVM splits TIR across **`tvm.tirx`** (IR nodes, functors, `verify_ssa`, `verify_well_formed`, `undefined_vars`) and **`tvm.s_tir`** (schedule-block analyses and transforms); there is **no `tvm.tir` module**. Raw TIR `PassConfigKey` string values likewise use `"tirx.*"` (`"tirx.disable_vectorize"`, `"tirx.disable_storage_rewrite"`, `"tirx.merge_static_smem"`, `"tirx.noalias"`, `"tirx.disable_cse_tir"`, `"tirx.Simplify"`), with `"tir.enable_equiv_terms_in_cse_tir"` (`PassConfigKey.TIR_ENABLE_EQUIV_TERMS_IN_CSE`) as the sole `"tir.*"` exception. Prefer `tilelang.PassConfigKey` enum members over raw strings.

## GPU-Free Source Emission (`tilelang.tools.compile_only`)

Lower a kernel with `enable_device_compile=False` (no GPU, driver, or `nvcc` invocation required; CUDA wheels must include CUDA codegen FFI):

```bash
python -I -m tilelang.tools.compile_only \
  --target '{"kind":"cuda","arch":"sm_90a"}' \
  --output_file /tmp/kernel.cu kernel_def.py
```

- `--target` must be explicit (`auto` is rejected); bare `--target cuda` pins `sm_80`, while JSON (`'{"kind":"cuda","arch":"sm_90a"}'`) or `'cuda -arch=sm_90'` targets a specific SM.
- `--output_file` must differ from `input_file`; `compile_only` unlinks any pre-existing output file before lowering so failed runs never leave stale code. Guard host tensor allocations and launches under `if __name__ == "__main__":` because the CLI imports `input_file`.
- **Zero-arg CLI caveat**: CLI `compile_only` discovers the first `@tilelang.jit` or `PrimFunc` in module order and calls `obj.get_tir()` with **zero arguments**. Unbound eager `@tilelang.jit` functions (or parameterized lazy factories without defaults) fail in CLI mode unless wrapped in a zero-arg helper; otherwise pass specialized TIR directly in Python:

```python
from tilelang.tools.compile_only import compile_kernel_source

cuda_src = compile_kernel_source(eager_fn.get_tir(a, b), target={"kind": "cuda", "arch": "sm_90a"})
```

## Pass-by-Pass Lowering Trace (`TL_LOWER_TRACE`)

Capture before/after TIR across every pass plus final device/host codegen on a cache miss:

```bash
TL_LOWER_TRACE=html TL_LOWER_TRACE_DIR=/tmp/tl-trace \
  TILELANG_DISABLE_CACHE=1 python repro.py
```

Modes: `1` / `html` (self-contained HTML), `terminal` (ANSI unified diff), or `both`. Output layout under `<TL_LOWER_TRACE_DIR>/<script_name>/`:

- `report.html` — symlink to the latest `.run_records/run_<timestamp>_<pid>_<id>/report.html` (flushed incrementally after every pass so crashes preserve partial traces, alongside raw `<phase>/<NN>_<Pass>_{before,after}.tir` snapshots).
- `codegen_device.cpp` (`.original`, `.latest`) — generated device kernel source.
- `codegen_host.cpp` (`.original`, `.latest`) — generated host launcher wrapper (emitted when the backend invokes host codegen, e.g. `tvm_ffi`).

### Edit-and-Recompile Rules

1. Run once with `TL_LOWER_TRACE=1` to initialize `codegen_device.cpp` and `codegen_device.cpp.original`.
2. Edit `codegen_device.cpp` (never edit `.original`) and re-run **without** `TILELANG_DISABLE_CACHE=1` blocking the trace session's source injection, using a source-compiling execution backend: **`execution_backend="nvrtc"`**, **`"cython"`**, or **`"cutedsl"`** (confirm `PATCHED` in console output).
3. On the default `"tvm_ffi"` backend, device code compiles directly from TIR to binary, so edits to `codegen_device.cpp` appear in trace diffs with a `NOTE` warning and are **not** recompiled. `codegen_host.cpp` is always diff-only (never edit-recompiled).
4. If both the TileLang program and `codegen_device.cpp` changed (`CONFLICT`), recover edits via `diff codegen_device.cpp.original.bak codegen_device.cpp.bak`, then backport verified fixes into TileLang DSL code.

Programmatic tracing without editable codegen files, or on isolated pass lists:

```python
from tilelang.tools import lower_trace as lt

lt.enable(mode="html", trace_dir="/tmp/tl-trace", codegen_output=None)
try:
    kernel = factory(M, N, K)
finally:
    lt.disable()

records = lt.lower_trace(tir, [tilelang.transform.Simplify()], mode="terminal")
```

## CUDA Structure-Tree Browser (`pass_visualizer.viewer`)

When line diffs obscure `SBlock`, tile-op, sync, and hardware-intrinsic nesting across `CUDAPassPipelineBodyPrologue`:

```bash
python -m tilelang.tools.pass_visualizer.viewer kernel_def.py \
  --factory gemm_factory --set M=1024 --set N=1024 --set K=1024 \
  --out /tmp/gemm_passes.html
```

Without `--factory`, the viewer auto-discovers the first `@tilelang.jit` kernel; passing `--factory NAME` accepts bare `@T.prim_func` factories as well as `@tilelang.jit`. It writes both `--out` (`.html`) and a greppable sibling `.txt` dump. Use `TL_LOWER_TRACE` when late backend passes or final codegen are needed.

## Python Source Line Correlation (`TL_EMIT_LINE_DIRECTIVES`)

`PassConfigKey.TL_EMIT_LINE_DIRECTIVES` and `TILELANG_EMIT_LINE_DIRECTIVES` accept integer levels:

- `0` (`False`, default): no `#line` directives.
- `1` (`True`): one `#line` per statement owning a TIR span (multi-line vectorized emissions or synthesized span-less statements can drift).
- **`2`**: **re-anchors every emitted source line**, including closing braces and synthesized statements (mapping span-less `PrimFunc`s to `<tilelang-generated>`). Use `2` so `nvcc -lineinfo`, PTX `.loc`, `compute-sanitizer`, and `ncu` map accurately back to Python lines.

## Layout Inference and Fragment Visualization

Inspect compiler-inferred fragment layouts via `pass_configs` on a cache miss:

```python
pass_configs = {
    tilelang.PassConfigKey.TL_LAYOUT_VISUALIZATION_ENABLE: True,
    # Omit TL_LAYOUT_VISUALIZATION_FORMATS for text-only stdout output!
    # For saved plots under ./tmp, set "png", "pdf", "svg", "all", or "png,svg":
    tilelang.PassConfigKey.TL_LAYOUT_VISUALIZATION_FORMATS: "svg",
}
```

- `TL_LAYOUT_VISUALIZATION_ENABLE: True` **always** prints textual fragment mappings (`Shape`, `Thread`, `Index`, `Replicate`) to stdout. Omit `TL_LAYOUT_VISUALIZATION_FORMATS` when Matplotlib (`tilelang[vis]`) is not needed.
- Plot explicit `T.Layout` or 2D `T.Fragment` objects directly—valid `formats` are `"pdf"`, `"png"`, `"svg"`, `"all"` (or comma-separated); **never pass `"txt"` to `plot_layout`**:

```python
import tilelang.language as T
from tilelang.tools.plot_layout import plot_layout, plot_fragment_tv

swizzle = T.Layout([8, 8], lambda i, j: (i, i ^ j))
plot_layout(swizzle, save_directory="/tmp/layouts", name="swizzle", formats="svg", view="input")
# For a T.Fragment's [local_index, thread_id] thread-value matrix:
plot_fragment_tv(frag, save_directory="/tmp/layouts", name="frag_tv", formats="svg")
```

For storage scopes, PTXAS register/spill checks, and shared-memory reuse intervals, see [buffer-lifetime-analysis.md](buffer-lifetime-analysis.md).

## Device Compiler Controls, Static Checks, and Logging

```python
kernel = tilelang.compile(
    prim_func,
    target="cuda",
    compile_flags=["--ptxas-options=--verbose"],  # or PassConfigKey.TL_DEVICE_COMPILE_FLAGS
    pass_configs={
        tilelang.PassConfigKey.TL_CUDA_COMPILER: "nvrtc",       # "nvcc" (default) or "nvrtc" on tvm_ffi
        tilelang.PassConfigKey.ARITH_Z3_RLIMIT: 100_000,        # per-check Z3 budget (0 = unlimited)
        tilelang.PassConfigKey.TL_ENABLE_DUMP_IR: True,
        tilelang.PassConfigKey.TL_DUMP_IR_DIR: "/tmp/tl-ir",
        tilelang.PassConfigKey.TL_PASS_PROFILE: True,           # or TILELANG_PASS_PROFILE=1
        tilelang.PassConfigKey.TL_PASS_PROFILE_THRESHOLD_MS: 1.0,
    },
)
```

- **Subprocess compile timeout**: set `TILELANG_COMPILE_TIMEOUT_SECONDS=120` to bound hung `nvcc` invocations.
- **Static IR & bounds checks**:
  - `VerifyBufferInit` runs by default and warns when a non-global buffer is read before any write (`TL_DISABLE_BUFFER_INIT_CHECK` disables; fix the missing init instead of silencing it).
  - `TILELANG_ENABLE_DATA_RACE_CHECK=1` (or `PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: False`) runs static parallel-loop race analysis (off by default due to unprovable-aliasing false positives).
  - `tvm.tirx.analysis`: `verify_ssa(func)`, `verify_well_formed(mod)`, `undefined_vars(stmt)`.
  - `tvm.s_tir.analysis.OOBChecker()` runs static bounds analysis; `tvm.s_tir.transform.InstrumentBoundCheckers()` injects runtime bounds instrumentation; `tvm.s_tir.analysis.verify_gpu_code(func, constraints)` checks caller-supplied GPU resource limits:

```python
from tilelang import tvm
from tvm.tirx import analysis as tirx_analysis
from tvm.s_tir import analysis as s_analysis

mod = tvm.IRModule({"main": tir})
assert tirx_analysis.verify_ssa(tir) and tirx_analysis.verify_well_formed(mod)
s_analysis.OOBChecker()(mod)  # static bounds check (raises on provable OOB)
```
- **Logging (`TILELANG_JIT_DIAGNOSTICS` vs. `TVM_LOG_DEBUG`)**:
  - `TILELANG_JIT_DIAGNOSTICS=1` logs start, completion, failure, and elapsed time of JIT lowering and adapter phases.
  - Runtime `TVM_LOG_DEBUG=1` (or file-scoped `TVM_LOG_DEBUG="DEFAULT=0,transform/layout_inference.cc=1"`, `-1` to mute a file) controls runtime verbosity for compiled `LOG(...)` statements, **not** `DLOG`/`DCHECK`/`VLOG`—those macros are stripped by dead-code elimination in Release builds and require compiling TileLang from source with `-DCMAKE_BUILD_TYPE=Debug` (which defines the compile-time `TVM_LOG_DEBUG` C++ macro).
