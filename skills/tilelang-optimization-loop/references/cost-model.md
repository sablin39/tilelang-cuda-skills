# Calibrated Cost Models for Broad Kernel Search

Use a calibrated analytical model only when its setup cost is amortized over a large tile/stage configuration search, or when measured timings contradict a naive byte/FLOP roofline. Correctness and the fixed GPU benchmark always decide promotion.

Pair this reference with [microbenchmark-calibration.md](../../profiling-tilelang-programs/references/microbenchmark-calibration.md) for device probes and [constraint-pruning.md](constraint-pruning.md) for hard legality filtering.

## Bundled starting probes

Run [stream_sweep.py](cost-model/stream_sweep.py) and [gemm_fit.py](cost-model/gemm_fit.py) from `references/cost-model/` in the task environment:

```bash
python stream_sweep.py --size-mib 512 --ctas-per-sm 1,2,4,8 --batches 5
python gemm_fit.py --shapes 64x64x64,128x128x64 --dtype float16 --batches 5
```

- `stream_sweep.py` measures whole-device copy GB/s across offered grid sizes (not per-SM residency or cold-DRAM-only bandwidth unless `--size-mib` exceeds L2 and cache flushing is accounted for).
- `gemm_fit.py` times a complete single-CTA load + `T.Pipelined` GEMM + store kernel (including prologue/drain and launch gaps), not isolated MMA instruction latency.

## Separate specifications, static floors, and calibrated fits

| Quantity | Source & valid use |
| --- | --- |
| **Logical FLOPs & bytes** | Authored HIR (`tilefoundry analyze --compute-cost --memory`) or exact formula; track logical vs loop-replicated physical traffic (note: HIR does not model CTA-cluster TMA multicast read sharing or skewed `all_to_allv` MoE routing) |
| **Ideal roofline floor (`ideal-ns`)** | Target specification rates (`tilefoundry analyze --roofline`); optimistic reference floor under stated cache assumptions |
| **Modeled wave/staging estimate (`predicted-ns`)** | `tilefoundry analyze --performance` (running-mesh waves + Little's-law cap over declared per-call in-flight bytes; models multi-stage TMA `CopyAsyncTensor` synchronously without cross-iteration overlap, omits SM100 `tcgen05` `smem -> tmem`, and ignores register spills) |
| **Calibrated prediction interval** | Device-matched probes + held-out shape/config residuals; ranks search candidates within the calibrated regime |
| **Promotion latency** | Uninstrumented `do_bench` / CUDA Event timing on passing candidates |

## Modeling pipeline staging, waves, and residency

1. **Per-access staging & Little's law**:
   - Throughput on a memory path is bounded by $\text{rate} \le \text{outstanding\_bytes} / \text{latency}$ as well as peak path bandwidth.
   - Distinguish concurrent in-flight bytes (`cp.async` / TMA stages issued ahead of wait) from synchronous loads sitting directly on the consumer's critical path. Adding buffer stages to already-hidden operands wastes SMEM without hiding an unpipelined critical-path load.
2. **Compiled resource ceilings & waves**:
   - Logical fragment sizes do not predict physical register allocation. Compile surviving candidates (`compile_flags=["--ptxas-options=--verbose"]` or `-Xptxas -v`) to read true registers/thread, dynamic SMEM, and local-memory spill bytes.
   - For uniform CTAs with $r_{\text{slots}}$ active blocks/SM across $\text{SMs}$, $\text{waves} = \lceil \text{CTAs} / (\text{SMs} \cdot r_{\text{slots}}) \rceil$. Account for tail-wave quantization (or compare persistent `T.PersistentTileScheduler` / Split-K schedules when grid size poorly divides wave capacity).
3. **Avoid double-counting**:
   - Keep units consistent (per-CTA bytes with per-CTA rates; whole-device bytes with active-grid device rates).
   - Serialize exposed dependent segments and overlap independent pipes (`max(t_compute, t_memory, t_exposed_chain)`) only within regimes validated on held-out shapes.

## Validate ranking quality

Hold out configurations near occupancy cliffs and ragged tails. Track top-$k$ recall and latency regret against measured benchmarks; always retain structural diversity and an exploration slice of deferred candidates so a miscalibrated fit cannot discard the true winner. Record `measured / ideal_reference` and `measured / predicted_median` under distinct labels in [stage-handoff.md](stage-handoff.md).
