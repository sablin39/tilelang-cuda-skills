# CUDA Debugging Tools

Minimize failing kernels to a deterministic reproducer with fixed inputs, an independent reference, checked CUDA API status codes, and an explicit `cudaDeviceSynchronize()` boundary that surfaces asynchronous device traps.

## Select the Compute Sanitizer subtool

| Subtool | Catches | Scope limit |
| --- | --- | --- |
| `memcheck` | Out-of-bounds, unaligned, or illegal global/shared/local accesses; leaks (`--leak-check full`) | Does not check mathematical values |
| `racecheck` | Shared-memory (`__shared__`) data races (RAW, WAR, WAW) | Does not detect global-memory races across CTAs |
| `initcheck` | Reads from uninitialized global device memory (`--track-unused-memory`) | Passing only means memory was written before read |
| `synccheck` | Divergent or illegal `__syncthreads()`, warp-sync, or barrier participation | Does not prove arbitrary custom `mbarrier` phase logic |
| `cuda-gdb` | Hardware exception coordinates, thread/warp registers, and backtraces | `-G` debug builds alter register allocation and timing |

Compile with `-O3 -lineinfo` so sanitizer backtraces report exact file and line numbers without altering release optimization schedules:

```bash
nvcc -std=c++17 --expt-relaxed-constexpr -O3 -lineinfo -arch=sm_90a kernel.cu -o repro

compute-sanitizer --tool memcheck  --error-exitcode 1 --show-backtrace yes --print-limit 20 ./repro
compute-sanitizer --tool racecheck --error-exitcode 1 ./repro
compute-sanitizer --tool initcheck --error-exitcode 1 ./repro
compute-sanitizer --tool synccheck --error-exitcode 1 ./repro
```

Useful flags:
- `--error-exitcode 1`: Forces a non-zero exit status when errors are detected even if the host binary exits 0.
- `--destroy-on-device-error kernel`: Terminates only the faulting kernel rather than tearing down the entire CUDA context.
- Always investigate the **first** reported fault first; cascading errors after a corrupted pointer or barrier trap are usually secondary noise.

## Batch `cuda-gdb` inspection and bounded `printf`

```bash
# Separate debug binary for stepping only — never benchmark a -G binary.
nvcc -std=c++17 --expt-relaxed-constexpr -g -G -arch=sm_90a kernel.cu -o repro_dbg
cuda-gdb -batch -ex run -ex bt -ex 'info cuda threads' ./repro_dbg
```

When using device `printf`, gate it tightly by single thread/block coordinates (`if (blockIdx.x == 0 && threadIdx.x == 0)`), keep all collective barriers/warpgroup ops **outside** the divergent `if`, flush via `cudaDeviceSynchronize()`, and re-run both correctness and `racecheck`/`synccheck` after removing instrumentation.

For TileLang-generated kernels, inspect TIR passes, layout inference, and generated CUDA source via [compiler-tools.md](../../tilelang/debugging-tilelang-programs/references/compiler-tools.md) (setting `PassConfigKey.TL_EMIT_LINE_DIRECTIVES: 2` so `compute-sanitizer` maps straight back to Python lines).
