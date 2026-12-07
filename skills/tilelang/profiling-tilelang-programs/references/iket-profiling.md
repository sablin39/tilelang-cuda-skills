# IKET In-Kernel Warp Profiling

Use `tilelang.tools.cuda.iket` when an operator timeline identifies the bottleneck kernel, and you need warp-level phase durations or scalar payloads inside that CUDA kernel. IKET injects device event stores into generated CUDA source, so always collect headline latency baselines separately without IKET enabled.

## Environment Probe and Backend Compatibility

TileLang ships the `tilelang.tools.cuda.iket` frontend and CUDA post-processing hook, while trace capture requires the external `iket` CLI/runtime (bundled with `nvidia-cutlass-dsl`):

```bash
python -c "import tilelang; from tilelang.tools.cuda import iket; print(tilelang.__version__)"
python -m iket.cli.main --help
```

If `iket.cli.main` is missing, report the active interpreter and fall back to Nsight or `%globaltimer` C++ tracing in [profiling-and-globaltimer.md](../../../cuda_skill/references/profiling-and-globaltimer.md) without installing or modifying packages unprompted.

- **Supported backends**: `target="cuda"` with **`execution_backend="tvm_ffi"`**, **`"cython"`**, or **`"nvrtc"`** (all three invoke `tilelang_callback_cuda_postproc` during CUDA C++ generation; **`"cutedsl"` is not supported**).
- **Architecture handling**: generated instrumentation emits `%cluster_ctarank` on SM90+ and cluster rank `0` on pre-Hopper targets.

## Instrument and Compile Inside `iket.session`

```python
import tilelang
import tilelang.language as T
from tilelang.tools.cuda import iket


def instrumented_add(n: int, threads: int = 128):
    @T.prim_func
    def main(
        A: T.Tensor((n,), T.float32),
        B: T.Tensor((n,), T.float32),
        C: T.Tensor((n,), T.float32),
    ):
        with T.Kernel(T.ceildiv(n, threads), threads=threads) as bx:
            with iket.range("block_total"):
                for tx in T.Parallel(threads):
                    i = bx * threads + tx
                    if i < n:
                        iket.mark("store_idx", payload=iket.payload(i, dtype="int32"))
                        C[i] = A[i] + B[i]
                        iket.mark("after_store")

    return main


out_dir = "/tmp/tilelang_iket_profile"
with iket.session(output_dir=out_dir, runtime_payloads=True):
    kernel = tilelang.compile(
        instrumented_add(1024),
        out_idx=-1,
        target="cuda",
        execution_backend="tvm_ffi",  # also works with "cython" or "nvrtc"
    )
```

### Instrumentation Rules

- **`iket.session(...)` lifecycle**: must wrap `tilelang.compile(...)` (or `@tilelang.jit` compilation) so the CUDA codegen post-processor is active. By default `disable_cache=True` bypasses `KernelCache` so uninstrumented or different-payload binaries are never reused; callback, payload mode, and cache state are process-global and restored on exit.
- **Ranges and markers**: `iket.range(name)` wraps a lexical region (`iket.range_push` / `iket.range_pop` and `iket.range_start` / `iket.range_end` are explicit equivalents). Events record at **warp granularity** (a 4-warp CTA emits 4 ranges per lexical `iket.range`). Event names are capped at 32 UTF-8 bytes.
- **32-bit scalar payloads (`runtime_payloads=True`)**: markers and range starts accept `iket.payload(expr, dtype="int32" | "uint32" | "float32")` (range ends take no payload). Without `runtime_payloads=True`, codegen omits runtime payload stores to keep marker records at 4 bytes. Do not reuse one event name with conflicting payload dtypes.

## Collect and Inspect Perfetto / JSON Traces

Build the CLI command programmatically with `iket.profile_command(["python", "target_script.py"], directory=out_dir)` (returns a quoted command string without executing) or run directly, keeping `--output-dir` matched to `iket.session(output_dir=...)`:

```bash
python -m iket.cli.main \
  --output-dir /tmp/tilelang_iket_profile \
  --clobber \
  profile \
  --postprocess all \
  -- \
  python target_script.py
```

`--postprocess all` writes `.pftrace`, `.pftrace.gz`, `.trace.json`, and `.html` artifacts under `/tmp/tilelang_iket_profile`:

```bash
# View in browser (or import the .pftrace file directly at https://ui.perfetto.dev):
python3 -m http.server 8080 --directory /tmp/tilelang_iket_profile
```

For programmatic inspection, `iket.trace_files(out_dir)` returns `.trace.json` paths ordered largest-first:

```python
import json
from tilelang.tools.cuda import iket

data = json.loads(iket.trace_files("/tmp/tilelang_iket_profile")[0].read_text())
names = data["stringTable"]
markers = [
    (names[m["markerNameIdx"]], m.get("payloadVal"))
    for m in data["launches"][0]["markers"]
]
print(markers[:8])
```

Note that trace `locIdx` entries are IKET runtime indices, not Python or TIR line numbers.

## Troubleshooting Missing Payloads or Patcher Failures

- **`payloadVal` absent in `.trace.json`**: confirm `iket.session(..., runtime_payloads=True)` wrapped compilation (not just execution) and the marker supplied `iket.payload(expr, dtype=...)`.
- **External IKET binary patcher rejects a payload kernel**: payload emission requires two separate 32-bit shared stores (`STS [addr]`, `STS [addr+0x4]`, `PMTRIG`). Inspect `nvdisasm kernel.cubin | grep -E "STS|PMTRIG"`—if `ptxas` fused them into `STS.64`, the volatile payload-store contract was bypassed.
