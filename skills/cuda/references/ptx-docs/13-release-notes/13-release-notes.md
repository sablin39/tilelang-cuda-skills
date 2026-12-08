<a id="release-notes"></a>
<a id="id706"></a>

# 13. Release Notes

This section describes the history of change in the PTX ISA and implementation. The first section describes ISA and implementation changes in the current release of PTX ISA version 9.5, and the remaining sections provide a record of changes in previous releases of PTX ISA versions back to PTX ISA version 2.0.


[Table 73](#release-notes-ptx-release-history) shows the PTX release history.


<a id="release-notes-ptx-release-history"></a>

**Table 73 PTX Release History**

| PTX ISA Version | CUDA Release | Supported Targets |
| --- | --- | --- |
| PTX ISA 1.0 | CUDA 1.0 | `sm_{10,11}` |
| PTX ISA 1.1 | CUDA 1.1 | `sm_{10,11}` |
| PTX ISA 1.2 | CUDA 2.0 | `sm_{10,11,12,13}` |
| PTX ISA 1.3 | CUDA 2.1 | `sm_{10,11,12,13}` |
| PTX ISA 1.4 | CUDA 2.2 | `sm_{10,11,12,13}` |
| PTX ISA 1.5 | driver r190 | `sm_{10,11,12,13}` |
| PTX ISA 2.0 | CUDA 3.0, driver r195 | `sm_{10,11,12,13}`, `sm_20` |
| PTX ISA 2.1 | CUDA 3.1, driver r256 | `sm_{10,11,12,13}`, `sm_20` |
| PTX ISA 2.2 | CUDA 3.2, driver r260 | `sm_{10,11,12,13}`, `sm_20` |
| PTX ISA 2.3 | CUDA 4.0, driver r270 | `sm_{10,11,12,13}`, `sm_20` |
| PTX ISA 3.0 | CUDA 4.1, driver r285 | `sm_{10,11,12,13}`, `sm_20` |
| PTX ISA 3.0 | CUDA 4.2, driver r295 | `sm_{10,11,12,13}`, `sm_20`, `sm_30` |
| PTX ISA 3.1 | CUDA 5.0, driver r302 | `sm_{10,11,12,13}`, `sm_20`, `sm_{30,35}` |
| PTX ISA 3.2 | CUDA 5.5, driver r319 | `sm_{10,11,12,13}`, `sm_20`, `sm_{30,35}` |
| PTX ISA 4.0 | CUDA 6.0, driver r331 | `sm_{10,11,12,13}`, `sm_20`, `sm_{30,32,35}`, `sm_50` |
| PTX ISA 4.1 | CUDA 6.5, driver r340 | `sm_{10,11,12,13}`, `sm_20`, `sm_{30,32,35,37}`, `sm_{50,52}` |
| PTX ISA 4.2 | CUDA 7.0, driver r346 | `sm_{10,11,12,13}`, `sm_20`, `sm_{30,32,35,37}`, `sm_{50,52,53}` |
| PTX ISA 4.3 | CUDA 7.5, driver r352 | `sm_{10,11,12,13}`, `sm_20`, `sm_{30,32,35,37}`, `sm_{50,52,53}` |
| PTX ISA 5.0 | CUDA 8.0, driver r361 | `sm_{10,11,12,13}`, `sm_20`, `sm_{30,32,35,37}`, `sm_{50,52,53}`, `sm_{60,61,62}` |
| PTX ISA 6.0 | CUDA 9.0, driver r384 | `sm_{10,11,12,13}`, `sm_20`, `sm_{30,32,35,37}`, `sm_{50,52,53}`, `sm_{60,61,62}`, `sm_70` |
| PTX ISA 6.1 | CUDA 9.1, driver r387 | `sm_{10,11,12,13}`, `sm_20`, `sm_{30,32,35,37}`, `sm_{50,52,53}`, `sm_{60,61,62}`, `sm_70`, `sm_72` |
| PTX ISA 6.2 | CUDA 9.2, driver r396 | `sm_{10,11,12,13}`, `sm_20`, `sm_{30,32,35,37}`, `sm_{50,52,53}`, `sm_{60,61,62}`, `sm_70`, `sm_72` |
| PTX ISA 6.3 | CUDA 10.0, driver r400 | `sm_{10,11,12,13}`, `sm_20`, `sm_{30,32,35,37}`, `sm_{50,52,53}`, `sm_{60,61,62}`, `sm_70`, `sm_72`, `sm_75` |
| PTX ISA 6.4 | CUDA 10.1, driver r418 | `sm_{10,11,12,13}`, `sm_20`, `sm_{30,32,35,37}`, `sm_{50,52,53}`, `sm_{60,61,62}`, `sm_70`, `sm_72`, `sm_75` |
| PTX ISA 6.5 | CUDA 10.2, driver r440 | `sm_{10,11,12,13}`, `sm_20`, `sm_{30,32,35,37}`, `sm_{50,52,53}`, `sm_{60,61,62}`, `sm_70`, `sm_72`, `sm_75` |
| PTX ISA 7.0 | CUDA 11.0, driver r445 | `sm_{10,11,12,13}`, `sm_20`, `sm_{30,32,35,37}`, `sm_{50,52,53}`, `sm_{60,61,62}`, `sm_{70,72,75}`, `sm_80` |
| PTX ISA 7.1 | CUDA 11.1, driver r455 | `sm_{10,11,12,13}`, `sm_20`, `sm_{30,32,35,37}`, `sm_{50,52,53}`, `sm_{60,61,62}`, `sm_{70,72,75}`, `sm_{80,86}` |
| PTX ISA 7.2 | CUDA 11.2, driver r460 | `sm_{10,11,12,13}`, `sm_20`, `sm_{30,32,35,37}`, `sm_{50,52,53}`, `sm_{60,61,62}`, `sm_{70,72,75}`, `sm_{80,86}` |
| PTX ISA 7.3 | CUDA 11.3, driver r465 | `sm_{10,11,12,13}`, `sm_20`, `sm_{30,32,35,37}`, `sm_{50,52,53}`, `sm_{60,61,62}`, `sm_{70,72,75}`, `sm_{80,86}` |
| PTX ISA 7.4 | CUDA 11.4, driver r470 | `sm_{10,11,12,13}`, `sm_20`, `sm_{30,32,35,37}`, `sm_{50,52,53}`, `sm_{60,61,62}`, `sm_{70,72,75}`, `sm_{80,86,87}` |
| PTX ISA 7.5 | CUDA 11.5, driver r495 | `sm_{10,11,12,13}`, `sm_20`, `sm_{30,32,35,37}`, `sm_{50,52,53}`, `sm_{60,61,62}`, `sm_{70,72,75}`, `sm_{80,86,87}` |
| PTX ISA 7.6 | CUDA 11.6, driver r510 | `sm_{10,11,12,13}`, `sm_20`, `sm_{30,32,35,37}`, `sm_{50,52,53}`, `sm_{60,61,62}`, `sm_{70,72,75}`, `sm_{80,86,87}` |
| PTX ISA 7.7 | CUDA 11.7, driver r515 | `sm_{10,11,12,13}`, `sm_20`, `sm_{30,32,35,37}`, `sm_{50,52,53}`, `sm_{60,61,62}`, `sm_{70,72,75}`, `sm_{80,86,87}` |
| PTX ISA 7.8 | CUDA 11.8, driver r520 | `sm_{10,11,12,13}`, `sm_20`, `sm_{30,32,35,37}`, `sm_{50,52,53}`, `sm_{60,61,62}`, `sm_{70,72,75}`, `sm_{80,86,87,89}`, `sm_90` |
| PTX ISA 8.0 | CUDA 12.0, driver r525 | `sm_{10,11,12,13}`, `sm_20`, `sm_{30,32,35,37}`, `sm_{50,52,53}`, `sm_{60,61,62}`, `sm_{70,72,75}`, `sm_{80,86,87,89}`, `sm_{90,90a}` |
| PTX ISA 8.1 | CUDA 12.1, driver r530 | `sm_{10,11,12,13}`, `sm_20`, `sm_{30,32,35,37}`, `sm_{50,52,53}`, `sm_{60,61,62}`, `sm_{70,72,75}`, `sm_{80,86,87,89}`, `sm_{90,90a}` |
| PTX ISA 8.2 | CUDA 12.2, driver r535 | `sm_{10,11,12,13}`, `sm_20`, `sm_{30,32,35,37}`, `sm_{50,52,53}`, `sm_{60,61,62}`, `sm_{70,72,75}`, `sm_{80,86,87,89}`, `sm_{90,90a}` |
| PTX ISA 8.3 | CUDA 12.3, driver r545 | `sm_{10,11,12,13}`, `sm_20`, `sm_{30,32,35,37}`, `sm_{50,52,53}`, `sm_{60,61,62}`, `sm_{70,72,75}`, `sm_{80,86,87,89}`, `sm_{90,90a}` |
| PTX ISA 8.4 | CUDA 12.4, driver r550 | `sm_{10,11,12,13}`, `sm_20`, `sm_{30,32,35,37}`, `sm_{50,52,53}`, `sm_{60,61,62}`, `sm_{70,72,75}`, `sm_{80,86,87,89}`, `sm_{90,90a}` |
| PTX ISA 8.5 | CUDA 12.5, driver r555 | `sm_{10,11,12,13}`, `sm_20`, `sm_{30,32,35,37}`, `sm_{50,52,53}`, `sm_{60,61,62}`, `sm_{70,72,75}`, `sm_{80,86,87,89}`, `sm_{90,90a}` |
| PTX ISA 8.5 | CUDA 12.6, driver r560 | `sm_{10,11,12,13}`, `sm_20`, `sm_{30,32,35,37}`, `sm_{50,52,53}`, `sm_{60,61,62}`, `sm_{70,72,75}`, `sm_{80,86,87,89}`, `sm_{90,90a}` |
| PTX ISA 8.6 | CUDA 12.7, driver r565 | `sm_{10,11,12,13}`, `sm_20`, `sm_{30,32,35,37}`, `sm_{50,52,53}`, `sm_{60,61,62}`, `sm_{70,72,75}`, `sm_{80,86,87,89}`, `sm_{90,90a}`, `sm_{100,100a,101,101a}` |
| PTX ISA 8.7 | CUDA 12.8, driver r570 | `sm_{10,11,12,13}`, `sm_20`, `sm_{30,32,35,37}`, `sm_{50,52,53}`, `sm_{60,61,62}`, `sm_{70,72,75}`, `sm_{80,86,87,89}`, `sm_{90,90a}`, `sm_{100,100,101,101a}`, `sm_{120,120a}` |
| PTX ISA 8.8 | CUDA 12.9, driver r575 | `sm_{10,11,12,13}`, `sm_20`, `sm_{30,32,35,37}`, `sm_{50,52,53}`, `sm_{60,61,62}`, `sm_{70,72,75}`, `sm_{80,86,87,89}`, `sm_{90,90a}`, `sm_{100,100f,100a,101,101f,101a,103,103f,103a}`, `sm_{120,120f,120a,121,121f,121a}` |
| PTX ISA 9.0 | CUDA 13.0, driver r580 | `sm_{10,11,12,13}`, `sm_20`, `sm_{30,32,35,37}`, `sm_{50,52,53}`, `sm_{60,61,62}`, `sm_{70,72,75}`, `sm_{80,86,87,88,89}`, `sm_{90,90a}`, `sm_{100,100f,100a,103,103f,103a}`, `sm_{110,110f,110a}`, `sm_{120,120f,120a,121,121f,121a}` |
| PTX ISA 9.1 | CUDA 13.1, driver r590 | `sm_{10,11,12,13}`, `sm_20`, `sm_{30,32,35,37}`, `sm_{50,52,53}`, `sm_{60,61,62}`, `sm_{70,72,75}`, `sm_{80,86,87,88,89}`, `sm_{90,90a}`, `sm_{100,100f,100a,103,103f,103a}`, `sm_{110,110f,110a}`, `sm_{120,120f,120a,121,121f,121a}` |
| PTX ISA 9.2 | CUDA 13.2, driver r595 | `sm_{10,11,12,13}`, `sm_20`, `sm_{30,32,35,37}`, `sm_{50,52,53}`, `sm_{60,61,62}`, `sm_{70,72,75}`, `sm_{80,86,87,88,89}`, `sm_{90,90a}`, `sm_{100,100f,100a,103,103f,103a}`, `sm_{110,110f,110a}`, `sm_{120,120f,120a,121,121f,121a}` |
| PTX ISA 9.3 | CUDA 13.3, driver r610 | `sm_{10,11,12,13}`, `sm_20`, `sm_{30,32,35,37}`, `sm_{50,52,53}`, `sm_{60,61,62}`, `sm_{70,72,75}`, `sm_{80,86,87,88,89}`, `sm_{90,90a}`, `sm_{100,100f,100a,103,103f,103a}`, `sm_{110,110f,110a}`, `sm_{120,120f,120a,121,121f,121a}` |
| PTX ISA 9.4 | CUDA 13.4, driver r615 | `sm_{10,11,12,13}`, `sm_20`, `sm_{30,32,35,37}`, `sm_{50,52,53}`, `sm_{60,61,62}`, `sm_{70,72,75}`, `sm_{80,86,87,88,89}`, `sm_{90,90a}`, `sm_{100,100f,100a,103,103f,103a,107,107f,107a}`, `sm_{110,110f,110a}`, `sm_{120,120f,120a,121,121f,121a}` |
| PTX ISA 9.5 | CUDA 13.5, driver r620 | `sm_{10,11,12,13}`, `sm_20`, `sm_{30,32,35,37}`, `sm_{50,52,53}`, `sm_{60,61,62}`, `sm_{70,72,75}`, `sm_{80,86,87,88,89}`, `sm_{90,90a}`, `sm_{100,100f,100a,103,103f,103a,107,107f,107a}`, `sm_{110,110f,110a}`, `sm_{120,120f,120a,121,121f,121a}` |


[Table 74](#release-notes-a-spec-f-spec-ptx-feature-release-history) shows the release history of arch-specific and family-specific PTX instructions. Apart from PTX instructions, other features and constructs that are architecture-specific and family-specific are described in following sections:


  * [Restriction on Tensor Copy instructions](../9-instruction-set/9.7.10.28-data-movement-and-conversion-instructions-asynchronous-copy.md#data-movement-and-conversion-instructions-tensor-copy-restrictions)

  * [TensorCore 5th Generation Matrix Shape Target ISA Notes](../9-instruction-set/9.7.18.2-matrix-and-data-movement-shape.md#tcgen05-matrix-shape-target-isa-note)

  * [TensorCore 5th Generation Instruction Memory Descriptor Target ISA Notes](../9-instruction-set/9.7.18.4-matrix-descriptors.md#tcgen05-instruction-memory-descriptor-target-isa-note)

  * [Block Scaling for tcgen05.mma](../9-instruction-set/9.7.18.10-tensorcore-5th-generation-matrix-multiply-and-accumulate-operations.md#tcgen05-block-scaling)


<a id="release-notes-a-spec-f-spec-ptx-feature-release-history"></a>

**Table 74 Arch-specific/ Family-specific PTX Features Release History**

| Instruction | Variant | PTX ISA Version | Supported Targets |
| --- | --- | --- | --- |
| `tensormap.replace` | Base variant | 8.3 | `sm_90a` |
| `tensormap.replace` | Base variant | 8.6 | `sm_100a`, `sm_120a` |
| `tensormap.replace` | Base variant | 8.8 | `sm_100f`, `sm_120f` |
| `tensormap.replace` | Base variant | 9.0 | `sm_110f` |
| `tensormap.replace` | `tensormap.replace.swizzle_atomicity` | 8.6 | `sm_100a`, `sm_120a` |
| `tensormap.replace` | `tensormap.replace.swizzle_atomicity` | 8.8 | `sm_100f`, `sm_120f` |
| `tensormap.replace` | `tensormap.replace.swizzle_atomicity` | 9.0 | `sm_110f` |
| `tensormap.replace` | `.elemtype` for `.field3` with values `13`, `14`, `15` for `new_val` | 8.7 | `sm_100a`, `sm_120a` |
| `tensormap.replace` | `.elemtype` for `.field3` with values `13`, `14`, `15` for `new_val` | 8.8 | `sm_100f`, `sm_120f` |
| `tensormap.replace` | `.elemtype` for `.field3` with values `13`, `14`, `15` for `new_val` | 9.0 | `sm_110f` |
| `tensormap.replace` | `.swizzle_mode` for `.field3` with value `4` for `new_val` | 8.8 | `sm_103a` |
| `tensormap.replace` | `.swizzle_mode` for `.field3` with value `4` for `new_val` | 9.4 | `sm_107a` |
| `tensormap.replace` | `tensormap.replace.alloc_class` | 9.5 | `sm_90a`, `sm_100f`, `sm_110f`, `sm_120f` |
| `tensormap.query. alloc_class_large` | Base variant | 9.5 | `sm_90a`, `sm_100f`, `sm_110f`, `sm_120f` |
| `wgmma.mma_async`, `wgmma.mma_async.sp`, `wgmma.fence`, `wgmma.commit_group`, `wgmma.wait_group` | Base variant | 8.0 | `sm_90a` |
| `setmaxnreg` | Base variant | 8.0 | `sm_90a` |
| `setmaxnreg` | Base variant | 8.6 | `sm_100a`, `sm_120a` |
| `setmaxnreg` | Base variant | 8.8 | `sm_100f`, `sm_120f` |
| `setmaxnreg` | Base variant | 9.0 | `sm_110f` |
| `set` | Types `.u8x4`, `.s8x4`, `.u16x2`, `.s16x2` | 9.4 | `sm_107f` |
| `multimem.ld_reduce`, `multimem.st`, `multimem.red` | Types `.e5m2`, `.e4m3`, `.e5m2x2`, `.e4m3x2`, `.e4m3x4`, `.e5m2x4` | 8.6 | `sm_100a`, `sm_120a`, `sm_121a` |
| `multimem.ld_reduce`, `multimem.st`, `multimem.red` | Types `.e5m2`, `.e4m3`, `.e5m2x2`, `.e4m3x2`, `.e4m3x4`, `.e5m2x4` | 8.8 | `sm_100f` |
| `multimem.ld_reduce`, `multimem.st`, `multimem.red` | Types `.e5m2`, `.e4m3`, `.e5m2x2`, `.e4m3x2`, `.e4m3x4`, `.e5m2x4` | 9.0 | `sm_110f` |
| `multimem.ld_reduce`, `multimem.st`, `multimem.red` | `.acc::f16` qualifier | 8.6 | `sm_100a`, `sm_120a`, `sm_121a` |
| `multimem.ld_reduce`, `multimem.st`, `multimem.red` | `.acc::f16` qualifier | 8.8 | `sm_100f` |
| `multimem.ld_reduce`, `multimem.st`, `multimem.red` | `.acc::f16` qualifier | 9.0 | `sm_110f` |
| `cvt` | * `.f32` to `.e2m1x2`/`.e2m3x2`/ `.e3m2x2`/`.ue8m0x2`<br>* `.e2m1x2`/`.e2m3x2`/`.e3m2x2` to `.f16x2`<br>* `.ue8m0x2` to `.bf16x2`<br>* `.bf16x2` to `.ue8m0x2` | 8.6 | `sm_100a`, `sm_120a` |
| `cvt` | * `.f32` to `.e2m1x2`/`.e2m3x2`/ `.e3m2x2`/`.ue8m0x2`<br>* `.e2m1x2`/`.e2m3x2`/`.e3m2x2` to `.f16x2`<br>* `.ue8m0x2` to `.bf16x2`<br>* `.bf16x2` to `.ue8m0x2` | 8.8 | `sm_100f`, `sm_120f` |
| `cvt` | * `.f32` to `.e2m1x2`/`.e2m3x2`/ `.e3m2x2`/`.ue8m0x2`<br>* `.e2m1x2`/`.e2m3x2`/`.e3m2x2` to `.f16x2`<br>* `.ue8m0x2` to `.bf16x2`<br>* `.bf16x2` to `.ue8m0x2` | 9.0 | `sm_110f` |
| `cvt` | `.rs` rounding mode | 8.7 | `sm_100a` |
| `cvt` | `.rs` rounding mode | 8.8 | `sm_103a` |
| `cvt` | `.s2f6x2` type | 9.1 | `sm_100a`, `sm_103a`, `sm_110a`, `sm_120a`, `sm_121a` |
| `cvt` | `.f16x2` to `.e2m1x2`/ `.e2m3x2`/`.e3m2x2` | 9.1 | `sm_100f`, `sm_110f`, `sm_120f` |
| `cvt` | `.bf16x2` to `.e2m1x2`/ `.e2m3x2`/`.e3m2x2`/`.e4m3x2`/ `.e5m2x2` | 9.1 | `sm_100f`, `sm_110f`, `sm_120f` |
| `cvt` | `.e2m1x2`/`.e2m3x2`/ `.e3m2x2`/`.e4m3x2`/`.e5m2x2` to `.bf16x2` | 9.2 | `sm_100f`, `sm_110f`, `sm_120f` |
| `cvt` | `.ue5m3x2` type | 9.4 | `sm_107f` |
| `cvt` | Qualifier `.scaled::n1::ue8m0` | 9.4 | `sm_107f` |
| `cvt` | Qualifier `.pzo` | 9.4 | `sm_107f` |
| `cvt` | `.rz` rounding mode for `.e4m3x2`/`.e5m2x2`/`.e2m3x2`/ `.e3m2x2`/`.e2m1x2` types | 9.4 | `sm_107f` |
| `cp.async.bulk.tensor` | `.tile::gather4` and `.im2col::w` with `.shared::cluster` as destination state space | 8.6 | `sm_100a` |
| `cp.async.bulk.tensor` | `.tile::gather4` and `.im2col::w` with `.shared::cluster` as destination state space | 8.8 | `sm_100f` |
| `cp.async.bulk.tensor` | `.tile::gather4` and `.im2col::w` with `.shared::cluster` as destination state space | 9.0 | `sm_110f` |
| `cp.async.bulk.tensor` | `.tile::scatter4` and `.im2col::w::128` | 8.6 | `sm_100a` |
| `cp.async.bulk.tensor` | `.tile::scatter4` and `.im2col::w::128` | 8.8 | `sm_100f` |
| `cp.async.bulk.tensor` | `.tile::scatter4` and `.im2col::w::128` | 9.0 | `sm_110f` |
| `cp.async.bulk.tensor` | `.cta_group` | 8.6 | `sm_100a` |
| `cp.async.bulk.tensor` | `.cta_group` | 8.8 | `sm_100f` |
| `cp.async.bulk.tensor` | `.cta_group` | 9.0 | `sm_110f` |
| `cp.async.bulk.tensor` | Qualifier `.multicast::cluster::32b` | 9.4 | `sm_107f` |
| `cp.async.bulk.tensor` | Qualifier `.im2col_no_offs::w` | 9.4 | `sm_107f` |
| `cp.async.bulk.tensor` | Qualifiers `.override::global_address` and `.override_attribute` | 9.4 | `sm_107f` |
| `cp.async.bulk.tensor` | Qualifier `.report_mechanism` | 9.4 | `sm_107f` |
| `cp.async.bulk.prefetch.tensor` | `.tile::gather4`, `.im2col::w`, `.im2col::w::128` | 8.6 | `sm_100a` |
| `cp.async.bulk.prefetch.tensor` | `.tile::gather4`, `.im2col::w`, `.im2col::w::128` | 8.8 | `sm_100f` |
| `cp.async.bulk.prefetch.tensor` | `.tile::gather4`, `.im2col::w`, `.im2col::w::128` | 9.0 | `sm_110f` |
| `cp.async.bulk.prefetch.tensor` | Qualifier `.level::eviction_priority` | 9.4 | `sm_107f` |
| `cp.async.bulk.prefetch.tensor` | Qualifiers `.override::global_address` and `.override_attribute` | 9.4 | `sm_107f` |
| `redux.sync` | Type `.f32` and `.abs`, `.NaN` qualifiers | 8.6 | `sm_100a` |
| `redux.sync` | Type `.f32` and `.abs`, `.NaN` qualifiers | 8.8 | `sm_100f` |
| `clusterlaunchcontrol.try_cancel` | `.multicast::cluster::all` | 8.6 | `sm_100a`, `sm_120a` |
| `clusterlaunchcontrol.try_cancel` | `.multicast::cluster::all` | 8.8 | `sm_100f`, `sm_120f` |
| `clusterlaunchcontrol.try_cancel` | `.multicast::cluster::all` | 9.0 | `sm_110f` |
| `ldmatrix` | * Shapes `.m16n16`, `.m8n16`<br>* Type `.b8`<br>* Qualifiers `.src_fmt`, `.dst_fmt` | 8.6 | `sm_100a`, `sm_120a` |
| `ldmatrix` | * Shapes `.m16n16`, `.m8n16`<br>* Type `.b8`<br>* Qualifiers `.src_fmt`, `.dst_fmt` | 8.8 | `sm_100f`, `sm_120f` |
| `ldmatrix` | * Shapes `.m16n16`, `.m8n16`<br>* Type `.b8`<br>* Qualifiers `.src_fmt`, `.dst_fmt` | 9.0 | `sm_110f` |
| `ldmatrix` | Types `.s8`, `.s4` for `.m8n16` shape | 9.4 | `sm_90a`, `sm_100f`, `sm_110f`, `sm_120f` |
| `stmatrix` | * Shapes `.m16n8`<br>* Type `.b8` | 8.6 | `sm_100a`, `sm_120a` |
| `stmatrix` | * Shapes `.m16n8`<br>* Type `.b8` | 8.8 | `sm_100f`, `sm_120f` |
| `stmatrix` | * Shapes `.m16n8`<br>* Type `.b8` | 9.0 | `sm_110f` |
| `tcgen05.alloc`, `tcgen05.dealloc`, `tcgen05.relinquish_alloc_permit` | Base variant | 8.6 | `sm_100a` |
| `tcgen05.alloc`, `tcgen05.dealloc`, `tcgen05.relinquish_alloc_permit` | Base variant | 8.8 | `sm_100f` |
| `tcgen05.alloc`, `tcgen05.dealloc`, `tcgen05.relinquish_alloc_permit` | Base variant | 9.0 | `sm_110f` |
| `tcgen05.alloc`, `tcgen05.dealloc` | Qualifier `.exclusive` | 9.4 | `sm_107f` |
| `tcgen05.ld`, `tcgen05.st`, `tcgen05.wait`, `tcgen05.cp`, `tcgen05.fence`, `tcgen05.commit` | Base variant | 8.6 | `sm_100a` |
| `tcgen05.ld`, `tcgen05.st`, `tcgen05.wait`, `tcgen05.cp`, `tcgen05.fence`, `tcgen05.commit` | Base variant | 8.8 | `sm_100f` |
| `tcgen05.ld`, `tcgen05.st`, `tcgen05.wait`, `tcgen05.cp`, `tcgen05.fence`, `tcgen05.commit` | Base variant | 9.0 | `sm_110f` |
| `tcgen05.commit` | Base variant | 8.6 | `sm_100a` |
| `tcgen05.commit` | Base variant | 8.8 | `sm_100f` |
| `tcgen05.commit` | Base variant | 9.0 | `sm_110f` |
| `tcgen05.commit` | Qualifier `.sync_restrict::shared::read::mma::a` | 9.4 | `sm_107f` |
| `tcgen05.commit` | Qualifier `.multicast::cluster::32b` | 9.4 | `sm_107f` |
| `tcgen05.ld.red` | Base variant | 8.8 | `sm_103f` |
| `tcgen05.ld.red` | Base variant | 9.0 | `sm_110f` |
| `tcgen05.shift` | Base variant | 8.6 | `sm_100a` |
| `tcgen05.shift` | Base variant | 8.8 | `sm_103a` |
| `tcgen05.shift` | Base variant | 9.0 | `sm_110a` |
| `tcgen05.shift` | Base variant | 9.4 | `sm_107a` |
| `tcgen05.mma` | Base variant | 8.6 | `sm_100a` |
| `tcgen05.mma` | Base variant | 8.8 | `sm_100f` |
| `tcgen05.mma` | Base variant | 9.0 | `sm_110f` |
| `tcgen05.mma` | Kind `.kind::i8` | 8.6 | `sm_100a` |
| `tcgen05.mma` | Kind `.kind::i8` | 9.0 | `sm_110a` |
| `tcgen05.mma` | Argument `scale-input-d` | 8.6 | `sm_100a` |
| `tcgen05.mma` | Argument `scale-input-d` | 8.8 | `sm_100f` |
| `tcgen05.mma` | Qualifiers `.scale_vec::1X`, `.scale_vec::2X`, `.scale_vec::4X` | 8.6 | `sm_100a` |
| `tcgen05.mma` | Qualifiers `.block16`, `.block32` | 8.8 | `sm_100f`, `sm_110f` |
| `tcgen05.mma` | K shape value `96` | 8.8 | `sm_103a` |
| `tcgen05.mma` | K shape value `96` | 9.4 | `sm_107a` |
| `tcgen05.mma` | Qualifier `.decompress::lut::b` | 9.4 | `sm_107f` |
| `tcgen05.mma` | Qualifiers `.collector::b::*` | 9.4 | `sm_107f` |
| `tcgen05.mma` | Qualifier `.kind::ti16` | 9.4 | `sm_107f` |
| `tcgen05.mma.sp` | Base variant | 8.6 | `sm_100a` |
| `tcgen05.mma.sp` | Base variant | 8.8 | `sm_100f` |
| `tcgen05.mma.sp` | Base variant | 9.0 | `sm_110f` |
| `tcgen05.mma.sp` | Kind `.kind::i8` | 8.6 | `sm_100a` |
| `tcgen05.mma.sp` | Kind `.kind::i8` | 9.0 | `sm_110a` |
| `tcgen05.mma.sp` | Kind `.kind::mxf4nvf4` and `.kind::mxf4` | 8.6 | `sm_100a` |
| `tcgen05.mma.sp` | Kind `.kind::mxf4nvf4` and `.kind::mxf4` | 8.8 | `sm_103a` |
| `tcgen05.mma.sp` | Kind `.kind::mxf4nvf4` and `.kind::mxf4` | 9.0 | `sm_110a` |
| `tcgen05.mma.sp` | Kind `.kind::mxf4nvf4` and `.kind::mxf4` | 9.4 | `sm_107a` |
| `tcgen05.mma.sp` | Argument `scale-input-d` | 8.6 | `sm_100a` |
| `tcgen05.mma.sp` | Argument `scale-input-d` | 8.8 | `sm_100f` |
| `tcgen05.mma.sp` | Qualifiers `.scale_vec::1X`, `.scale_vec::2X`, `.scale_vec::4X` | 8.6 | `sm_100a` |
| `tcgen05.mma.sp` | Qualifiers `.block16`, `.block32` | 8.8 | `sm_100f`, `sm_110f` |
| `tcgen05.mma.sp` | Qualifiers `.collector::b::*` | 9.4 | `sm_107f` |
| `tcgen05.mma.sp` | Qualifier `.kind::ti16` | 9.4 | `sm_107f` |
| `tcgen05.mma.ws`, `tcgen05.mma.ws.sp` | Base variant | 8.6 | `sm_100a` |
| `tcgen05.mma.ws`, `tcgen05.mma.ws.sp` | Base variant | 8.8 | `sm_100f` |
| `tcgen05.mma.ws`, `tcgen05.mma.ws.sp` | Base variant | 9.0 | `sm_110f` |
| `tcgen05.mma.ws`, `tcgen05.mma.ws.sp` | Kind `.kind::i8` | 8.6 | `sm_100a` |
| `tcgen05.mma.ws`, `tcgen05.mma.ws.sp` | Kind `.kind::i8` | 9.0 | `sm_110a` |
| `tcgen05.mma.ws`, `tcgen05.mma.ws.sp` | Qualifier `.kind::ti16` | 9.4 | `sm_107f` |
| `mma` | * Types `.e3m2`, `.e2m3`, `.e2m1`<br>* Qualifiers `.kind`, `.block_scale`, `.scale_vec_size` | 8.7 | `sm_120a` |
| `mma` | * Types `.e3m2`, `.e2m3`, `.e2m1`<br>* Qualifiers `.kind`, `.block_scale`, `.scale_vec_size` | 8.8 | `sm_120f` |
| `mma.sp` | * Types `.e3m2`, `.e2m3`, `.e2m1`<br>* Qualifiers `.kind`, `.block_scale`, `.scale_vec_size` | 8.7 | `sm_120a` |
| `mma.sp` | * Types `.e3m2`, `.e2m3`, `.e2m1`<br>* Qualifiers `.kind`, `.block_scale`, `.scale_vec_size` | 8.8 | `sm_120f` |
| `mma.sp` | Kind `.kind::mxf4nvf4` and `.kind::mxf4` | 8.7 | `sm_120a`, `sm_121a` |
| `add`, `sub`, `min`, `max`, `neg` | Types `.u8x4`, `.s8x4` | 9.2 | `sm_120f` |
| `add` | Types `.u16x2`, `.s16x2`, `.u32` with `.sat` qualifier | 9.2 | `sm_120f` |
| `add`, `sub`, `mul`, `fma` | Types `.f16x2`, `.bf16x2`, `.f32x2` | 9.4 | `sm_107f` |
| `add`, `sub`, `mul`, `fma` | FP8/FP6/FP4 x4 packed types | 9.4 | `sm_100a`, `sm_103a` |
| `applypriority.async.bulk`, `applypriority.async.bulk.tensor` | Base variant | 9.4 | `sm_107f` |
| `cp.async.bulk` | Qualifier `.multicast::cluster::32b` | 9.4 | `sm_107f` |
| `cp.async.bulk` | Qualifier `.report_mechanism` | 9.4 | `sm_107f` |
| `cp.async.bulk.prefetch` | Qualifier `.level::eviction_priority` | 9.4 | `sm_107f` |
| `cp.reduce.async.bulk.tensor` | Qualifier `.im2col_no_offs::w` | 9.4 | `sm_107f` |
| `cp.reduce.async.bulk.tensor` | Qualifiers `.override::global_address` and `.override_attribute` | 9.4 | `sm_107f` |
| `mbarrier.expect_tx`, `mbarrier.complete_tx`, `mbarrier.arrive`, `mbarrier.arrive_drop` | Qualifier `.multicast::cluster::32b` | 9.4 | `sm_107f` |
| `spcompress`, `spdecompress` | Base variant | 9.4 | `sm_107a` |
| `tcgen05.ld{.red}.spcompress` | Base variant | 9.4 | `sm_107a` |
| `trace.mark` | Base variant | 9.5 | `sm_107f` |
