# Optimize Forward and Backward as One Candidate

Use this mode whenever a differentiable operator or custom forward/backward pair is required. Load [testing-fwd-bwd-kernels](../../tilelang/testing-fwd-bwd-kernels/SKILL.md) for `torch.autograd.Function` mechanics and numerical gradient checks. Here, **one candidate** comprises the forward kernel, all backward kernels, their tile configurations, and the exact saved-state tuple `(outputs, aux)`.

## 1. Lock the paired contract and combined objective

- **Interface & state**: Record all forward inputs/outputs, every differentiable input/weight gradient, supported upstream-gradient layouts/strides, saved tensors (`ctx.save_for_backward`), and recomputation rules.
- **System-level saved-state co-design**: When the operator sits inside a memory-constrained layer stack or distributed step, audit its saved tensors with `tilefoundry autodiff --saved` ([codesign-and-subagent-tasks.md](../../designing-with-tilefoundry/references/codesign-and-subagent-tasks.md)) before tuning kernels — replacing bulky raw intermediates (`T x T` scores, gathered context tensors, `fp32` router temporaries) with compact auxiliary outputs (`lse`, chunk boundary states, `i64` indices, `bf16`/quantized projections) often cuts both HBM traffic and peak activation memory.
- **Benchmark scope**: Select winners on the **combined forward + backward latency** (including saved-state allocation, contiguous conversions, and per-call zeroing of `float32` atomic gradient buffers), while logging isolated forward and backward timings as diagnostics. Never promote a forward-only speedup that regresses the combined step or blows the saved-memory ceiling.

## 2. Joint optimization levers across both phases

- **Saved-state vs recomputation**: Saving a compact scalar/vector summary (`lse`, row norms, chunk states) avoids materializing $O(T^2)$ matrices while keeping backward compute cheap; saving large elementwise intermediates adds HBM writes in forward and HBM reads in backward that often lose to in-register recomputation.
- **Layout & transpose harmony**: Check whether a layout or pack order chosen for forward forces uncoalesced accesses or extra transpose launches in `dA`/`dB`/`dQ`/`dK`; tune tile shapes independently per backward kernel (`dQ` vs `dK,dV`).
- **Atomic accumulation elimination or staging**: Where backward reductions contend on global `T.atomic_add`, compare split-K / CTA-owned partition schedules (accumulating in `float32` registers/SMEM/TMEM and writing once) against vectorized `T.atomic_addx2` / `T.atomic_addx4` or SM90+ TMA atomic reductions (`use_tma=True`).

Inspect lowering and register/spill reports for **both** forward and backward kernels, and query [KernelWiki](kernelwiki.md) when adapting Hopper/Blackwell backward pipelines (such as FlashAttention backward warpgroup/TMEM schedules).

## 3. Record and promote the pair

| Field | Required evidence |
| --- | --- |
| **Identity** | Forward + backward source hashes, per-kernel configs, and parent candidate ID |
| **Saved state** | Exact tensor shapes, dtypes, bytes per token/layer, and recomputation choices |
| **Correctness** | Passing forward + all input/weight gradients across nonuniform cotangents, non-contiguous upstream grads, interleaved contexts, and repeated calls ([testing-fwd-bwd-kernels](../../tilelang/testing-fwd-bwd-kernels/SKILL.md)) |
| **Performance** | Combined fwd+bwd latency (selection metric) + separate fwd and bwd breakdown + variation |
| **Decision** | Promote/reject against combined objective and memory budget |
