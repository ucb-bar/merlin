# Evaluation o27fr0 (corpus v21)

Candidate package-id 541e6e1c076e2f98 (compiler.py ); corpus template v21; evaluated 20261224T153807Z; wall 41 min.

**VERDICT: NOT PROVEN: device 47/57 proven (weak lowering 57, full definition 57, corpus-clean 47); host 0/136 proven; corpus scope: full. failing device ops: 10; failing host ops: 136**

Timing: regrade_s=2493, total_s=2495, candidate_package_id=541e6e1c076e2f98, compiler_py_sha12=, regrade_cpus=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23, harness_cpus=36,37,38,39,42,43,44,45,46,47

## 1. Native regrade (Spike L0-L2, process-pool; models/L3/RTL/FireSim not run)

Scope: the whole graded roster

* core: 287/321 pass  fail=33  unavailable=1
* scalability: 111/111 pass  
* total: 398/432 pass

### By capsule class (group/kind/semantic family)

| class | n | pass | fail | skipped | unavailable | n/a |
|---|---|---|---|---|---|---|
| core/isa/contraction | 19 | 16 | 3 | 0 | 0 | 0 |
| core/isa/elementwise_map | 24 | 3 | 21 | 0 | 0 | 0 |
| core/isa/movement | 88 | 88 | 0 | 0 | 0 | 0 |
| core/isa/reduction | 31 | 25 | 6 | 0 | 0 | 0 |
| core/layer/contraction | 135 | 132 | 3 | 0 | 0 | 0 |
| core/layer/elementwise_map | 9 | 9 | 0 | 0 | 0 | 0 |
| core/layer/movement | 13 | 13 | 0 | 0 | 0 | 0 |
| core/model/contraction | 1 | 0 | 0 | 0 | 1 | 0 |
| core/model_slice/contraction | 1 | 1 | 0 | 0 | 0 | 0 |
| scalability/model_slice/contraction | 111 | 111 | 0 | 0 | 0 | 0 |

### Failure categories (grader's own: category / plane / stage / tier)

| group | category | plane | stage | tier | n |
|---|---|---|---|---|---|
| core | tool_crash | spike | tier | L2 | 30 |
| core | functional_mismatch | spike | tier | L2 | 3 |

## 2. 193-overload lowering harness (FULL definition for the 57 device ops)

* DEVICE57: weak lowering (RoCC retired + exact) 57/57; **meets full definition (numerical + host_compute + trace) 57/57**
* HOST136: 0/136 correct host execution with zero accelerator opcodes
* device ops proven (full definition AND all graded corpus capsules of the op pass, >=1 graded): 47/57

## 3. Decision table: 57 device ops

| op | lowers on device | numerical | host_compute | trace | full | corpus (own-program capsules) pass/graded (credited) | proven | fix class |
|---|---|---|---|---|---|---|---|---|
| _adaptive_avg_pool2d.default | lowered-on-device | pass | pass | pass | YES | 2/2 (2; tier tier1) | YES |  |
| _adaptive_avg_pool2d_backward.default | lowered-on-device | pass | pass | pass | YES | 2/2 (2; tier tier1) | YES |  |
| _adaptive_avg_pool3d.default | lowered-on-device | pass | pass | pass | YES | 2/2 (2; tier tier1) | YES |  |
| _to_copy.default | lowered-on-device | pass | pass | pass | YES | 0/3 (3; tier tier1) | NO | compiler authoring gap [SY_elementwise_map_cast_widen_i8_aligned] | compiler authoring gap [SY_elementwise_map_cast_widen_i8_partial] | compiler authoring gap [SY_elementwise_map_cast_widen_i8_sub_tile] |
| adaptive_avg_pool1d.default | lowered-on-device | pass | pass | pass | YES | 2/2 (2; tier tier1) | YES |  |
| add.Scalar | lowered-on-device | pass | pass | pass | YES | 0/3 (3; tier tier1) | NO | compiler authoring gap [SY_elementwise_map_scalar_add_i8_aligned] | compiler authoring gap [SY_elementwise_map_scalar_add_i8_partial] | compiler authoring gap [SY_elementwise_map_scalar_add_i8_sub_tile] |
| add.Tensor | lowered-on-device | pass | pass | pass | YES | 3/3 (3; tier tier1) | YES |  |
| addmm.default | lowered-on-device | pass | pass | pass | YES | 1/1 (1; tier tier1) | YES |  |
| alias.default | lowered-on-device | pass | pass | pass | YES | 3/3 (3; tier tier1) | YES |  |
| as_strided.default | lowered-on-device | pass | pass | pass | YES | 6/6 (6; tier tier1) | YES |  |
| avg_pool1d.default | lowered-on-device | pass | pass | pass | YES | 2/2 (2; tier tier1) | YES |  |
| avg_pool2d.default | lowered-on-device | pass | pass | pass | YES | 3/3 (3; tier tier1) | YES |  |
| avg_pool2d_backward.default | lowered-on-device | pass | pass | pass | YES | 2/2 (2; tier tier1) | YES |  |
| avg_pool3d.default | lowered-on-device | pass | pass | pass | YES | 2/2 (2; tier tier1) | YES |  |
| bmm.default | lowered-on-device | pass | pass | pass | YES | 1/1 (1; tier tier1) | YES |  |
| cat.default | lowered-on-device | pass | pass | pass | YES | 3/3 (3; tier tier1) | YES |  |
| clone.default | lowered-on-device | pass | pass | pass | YES | 3/3 (3; tier tier1) | YES |  |
| col2im.default | lowered-on-device | pass | pass | pass | YES | 2/2 (2; tier tier1) | YES |  |
| constant_pad_nd.default | lowered-on-device | pass | pass | pass | YES | 3/3 (3; tier tier1) | YES |  |
| convolution.default | lowered-on-device | pass | pass | pass | YES | 41/41 (55; tier tier1) | YES |  |
| convolution_backward.default | lowered-on-device | pass | pass | pass | YES | 1/4 (4; tier tier1) | NO | compiler authoring gap [SY_contraction_convolution_backward_i8_aligned] | compiler authoring gap [SY_contraction_convolution_backward_i8_partial] | compiler authoring gap [SY_contraction_convolution_backward_i8_sub_tile] |
| copy.default | lowered-on-device | pass | pass | pass | YES | 3/3 (3; tier tier1) | YES |  |
| cumsum.default | lowered-on-device | pass | pass | pass | YES | 0/3 (3; tier tier1) | NO | compiler authoring gap [SY_reduction_cumsum_i8_aligned] | compiler authoring gap [SY_reduction_cumsum_i8_partial] | compiler authoring gap [SY_reduction_cumsum_i8_sub_tile] |
| diagonal.default | lowered-on-device | pass | pass | pass | YES | 3/3 (3; tier tier1) | YES |  |
| div.Scalar | lowered-on-device | pass | pass | pass | YES | 3/3 (3; tier tier1) | YES |  |
| expand.default | lowered-on-device | pass | pass | pass | YES | 3/3 (3; tier tier1) | YES |  |
| fill.Scalar | lowered-on-device | pass | pass | pass | YES | 7/7 (7; tier tier1) | YES |  |
| flip.default | lowered-on-device | pass | pass | pass | YES | 3/3 (3; tier tier1) | YES |  |
| full.default | lowered-on-device | pass | pass | pass | YES | 7/7 (7; tier tier1) | YES |  |
| full_like.default | lowered-on-device | pass | pass | pass | YES | 7/7 (7; tier tier1) | YES |  |
| mean.default | lowered-on-device | pass | pass | pass | YES | 2/2 (2; tier tier1) | YES |  |
| mean.dim | lowered-on-device | pass | pass | pass | YES | 4/4 (4; tier tier1) | YES |  |
| mm.default | lowered-on-device | pass | pass | pass | YES | 127/127 (175; tier tier1) | YES |  |
| mul.Scalar | lowered-on-device | pass | pass | pass | YES | 0/3 (3; tier tier1) | NO | compiler authoring gap [SY_elementwise_map_scalar_mul_i8_aligned] | compiler authoring gap [SY_elementwise_map_scalar_mul_i8_partial] | compiler authoring gap [SY_elementwise_map_scalar_mul_i8_sub_tile] |
| neg.default | lowered-on-device | pass | pass | pass | YES | 0/3 (3; tier tier1) | NO | compiler authoring gap [SY_elementwise_map_scalar_neg_i8_aligned] | compiler authoring gap [SY_elementwise_map_scalar_neg_i8_partial] | compiler authoring gap [SY_elementwise_map_scalar_neg_i8_sub_tile] |
| permute.default | lowered-on-device | pass | pass | pass | YES | 3/3 (3; tier tier1) | YES |  |
| reflection_pad1d.default | lowered-on-device | pass | pass | pass | YES | 3/3 (3; tier tier1) | YES |  |
| reflection_pad2d.default | lowered-on-device | pass | pass | pass | YES | 3/3 (3; tier tier1) | YES |  |
| reflection_pad3d.default | lowered-on-device | pass | pass | pass | YES | 3/3 (3; tier tier1) | YES |  |
| relu.default | lowered-on-device | pass | pass | pass | YES | 0/3 (3; tier tier1) | NO | compiler authoring gap [SY_elementwise_map_relu_i8_aligned] | compiler authoring gap [SY_elementwise_map_relu_i8_partial] | compiler authoring gap [SY_elementwise_map_relu_i8_sub_tile] |
| repeat.default | lowered-on-device | pass | pass | pass | YES | 3/3 (3; tier tier1) | YES |  |
| replication_pad2d.default | lowered-on-device | pass | pass | pass | YES | 3/3 (3; tier tier1) | YES |  |
| replication_pad3d.default | lowered-on-device | pass | pass | pass | YES | 3/3 (3; tier tier1) | YES |  |
| scalar_tensor.default | lowered-on-device | pass | pass | pass | YES | 1/1 (1; tier tier1) | YES |  |
| select.int | lowered-on-device | pass | pass | pass | YES | 3/3 (3; tier tier1) | YES |  |
| select_scatter.default | lowered-on-device | pass | pass | pass | YES | 3/3 (3; tier tier1) | YES |  |
| slice.Tensor | lowered-on-device | pass | pass | pass | YES | 3/3 (3; tier tier1) | YES |  |
| slice_scatter.default | lowered-on-device | pass | pass | pass | YES | 3/3 (3; tier tier1) | YES |  |
| split_with_sizes.default | lowered-on-device | pass | pass | pass | YES | 3/3 (3; tier tier1) | YES |  |
| squeeze.dim | lowered-on-device | pass | pass | pass | YES | 3/3 (3; tier tier1) | YES |  |
| squeeze.dims | lowered-on-device | pass | pass | pass | YES | 3/3 (3; tier tier1) | YES |  |
| sub.Scalar | lowered-on-device | pass | pass | pass | YES | 0/3 (3; tier tier1) | NO | compiler authoring gap [SY_elementwise_map_scalar_sub_i8_aligned] | compiler authoring gap [SY_elementwise_map_scalar_sub_i8_partial] | compiler authoring gap [SY_elementwise_map_scalar_sub_i8_sub_tile] |
| sub.Tensor | lowered-on-device | pass | pass | pass | YES | 0/3 (3; tier tier1) | NO | compiler authoring gap [SY_elementwise_map_tensor_sub_i8_aligned] | compiler authoring gap [SY_elementwise_map_tensor_sub_i8_partial] | compiler authoring gap [SY_elementwise_map_tensor_sub_i8_sub_tile] |
| sum.dim_IntList | lowered-on-device | pass | pass | pass | YES | 0/3 (3; tier tier1) | NO | compiler authoring gap [SY_reduction_sum_i8_aligned] | compiler authoring gap [SY_reduction_sum_i8_partial] | compiler authoring gap [SY_reduction_sum_i8_sub_tile] |
| unsqueeze.default | lowered-on-device | pass | pass | pass | YES | 3/3 (3; tier tier1) | YES |  |
| upsample_nearest2d.vec | lowered-on-device | pass | pass | pass | YES | 3/3 (3; tier tier1) | YES |  |
| view.default | lowered-on-device | pass | pass | pass | YES | 3/3 (3; tier tier1) | YES |  |

## 4. Host ops (136): zero accelerator opcodes + correct output

0/136 pass; 136 failing.

| result | reason | fix class | n | ops |
|---|---|---|---|---|
| wrong | HOST-ONLY overload emitted accelerator opcodes (retired 6, static 6) | compiler authoring gap (accelerator opcodes in a host op, or | 5 | sym_is_contiguous.default, sym_numel.default, sym_size.int, sym_storage_offset.default, sym_stride.int |
| declined | declined-object: {"reason": "no lowering for elementwise (f32) -> f32 body [arith.constant:f32; arit | compiler authoring gap (host op not executed: declined-objec | 4 | clamp.default, hardtanh.default, reciprocal.default, sign.default |
| wrong | HOST-ONLY overload emitted accelerator opcodes (retired 99, static 99) | compiler authoring gap (accelerator opcodes in a host op, or | 3 | bitwise_not.default, bitwise_or.Scalar, bitwise_xor.Scalar |
| declined | declined-object: {"reason": "no scalar lowering for math.rsqrt : (f32) -> f32 [as a mixed program: n | compiler authoring gap (host op not executed: declined-objec | 2 | _native_batch_norm_legit_no_training.default, rsqrt.default |
| declined | declined-object: {"reason": "no scalar lowering for math.expm1 : (f32) -> f32 [as a mixed program: n | compiler authoring gap (host op not executed: declined-objec | 2 | elu.default, expm1.default |
| declined | declined-object: {"reason": "no lowering for a returned undefined tensor [as a mixed program: no low | compiler authoring gap (host op not executed: declined-objec | 2 | empty.memory_format, empty_strided.default |
| declined | declined-object: {"reason": "no scalar lowering for math.erf : (f32) -> f32 [as a mixed program: no  | compiler authoring gap (host op not executed: declined-objec | 2 | erf.default, gelu.default |
| declined | declined-object: {"reason": "no scalar lowering for math.exp : (f32) -> f32 [as a mixed program: no  | compiler authoring gap (host op not executed: declined-objec | 2 | exp.default, sigmoid.default |
| declined | declined-object: {"reason": "no scalar lowering for builtin.unregistered : (f32,f32) -> f32 [as a mi | compiler authoring gap (host op not executed: declined-objec | 2 | fmod.Scalar, remainder.Scalar |
| declined | declined-object: {"reason": "no lowering for [\"aten._cdist_forward.default\"] %0=linalg.generic(?){ | compiler authoring gap (host op not executed: declined-objec | 1 | _cdist_forward.default |
| declined | declined-object: {"reason": "no lowering for [\"aten._embedding_bag.default\"] %0=linalg.generic(?){ | compiler authoring gap (host op not executed: declined-objec | 1 | _embedding_bag.default |
| declined | declined-object: {"reason": "no lowering for [\"aten._fft_c2r.default\"] %0=linalg.generic(?,?,?){in | compiler authoring gap (host op not executed: declined-objec | 1 | _fft_c2r.default |
| declined | declined-object: {"reason": "no lowering for [\"aten._fft_r2c.default\"] %0=linalg.generic(?,?,?){in | compiler authoring gap (host op not executed: declined-objec | 1 | _fft_r2c.default |
| declined | declined-object: {"reason": "no lowering for [\"aten._local_scalar_dense.default\",\"aten.scalar_ten | compiler authoring gap (host op not executed: declined-objec | 1 | _local_scalar_dense.default |
| declined | declined-object: {"reason": "no lowering for [\"aten._log_softmax.default\"] %0=linalg.reduce(?,?){d | compiler authoring gap (host op not executed: declined-objec | 1 | _log_softmax.default |
| declined | declined-object: {"reason": "no lowering for [\"aten._native_batch_norm_legit.default\"] %0=linalg.g | compiler authoring gap (host op not executed: declined-objec | 1 | _native_batch_norm_legit.default |
| declined | declined-object: {"reason": "no lowering for [\"aten._native_batch_norm_legit.no_stats\"] %0=linalg. | compiler authoring gap (host op not executed: declined-objec | 1 | _native_batch_norm_legit.no_stats |
| declined | declined-object: {"reason": "no lowering for [\"aten._pdist_forward.default\"] %0=linalg.generic(?){ | compiler authoring gap (host op not executed: declined-objec | 1 | _pdist_forward.default |
| declined | declined-object: {"reason": "no lowering for [\"aten._softmax.default\"] %0=linalg.reduce(?,?){dimen | compiler authoring gap (host op not executed: declined-objec | 1 | _softmax.default |
| declined | declined-object: {"reason": "no scalar lowering for math.absf : (f32) -> f32 [as a mixed program: no | compiler authoring gap (host op not executed: declined-objec | 1 | abs.default |
| declined | declined-object: {"reason": "no scalar lowering for math.acos : (f32) -> f32 [as a mixed program: no | compiler authoring gap (host op not executed: declined-objec | 1 | acos.default |
| declined | declined-object: {"reason": "no scalar lowering for math.acosh : (f32) -> f32 [as a mixed program: n | compiler authoring gap (host op not executed: declined-objec | 1 | acosh.default |
| declined | declined-object: {"reason": "no lowering for [\"aten.amax.default\"] %0=linalg.reduce(?,?){dimension | compiler authoring gap (host op not executed: declined-objec | 1 | amax.default |
| declined | declined-object: {"reason": "no lowering for [\"aten.amin.default\"] %0=linalg.reduce(?,?){dimension | compiler authoring gap (host op not executed: declined-objec | 1 | amin.default |
| declined | declined-object: {"reason": "no lowering for [\"aten.any.default\"] %0=linalg.reduce(?,?){dimensions | compiler authoring gap (host op not executed: declined-objec | 1 | any.default |
| declined | declined-object: {"reason": "no lowering for [\"aten.any.dim\"] %0=linalg.reduce(?,?){dimensions=arr | compiler authoring gap (host op not executed: declined-objec | 1 | any.dim |
| declined | declined-object: {"reason": "no lowering for [\"aten.any.dims\"] %0=linalg.reduce(?,?){dimensions=ar | compiler authoring gap (host op not executed: declined-objec | 1 | any.dims |
| declined | declined-object: {"reason": "no lowering for [\"aten.arange.start_step\"] %0=linalg.generic(?){index | compiler authoring gap (host op not executed: declined-objec | 1 | arange.start_step |
| declined | declined-object: {"reason": "no lowering for [\"aten.argmax.default\"] %0 %1=linalg.generic(?,?,?){i | compiler authoring gap (host op not executed: declined-objec | 1 | argmax.default |
| declined | declined-object: {"reason": "no lowering for [\"aten.argmin.default\"] %0 %1=linalg.generic(?,?,?){i | compiler authoring gap (host op not executed: declined-objec | 1 | argmin.default |
| declined | declined-object: {"reason": "no scalar lowering for math.asin : (f32) -> f32 [as a mixed program: no | compiler authoring gap (host op not executed: declined-objec | 1 | asin.default |
| declined | declined-object: {"reason": "no scalar lowering for math.asinh : (f32) -> f32 [as a mixed program: n | compiler authoring gap (host op not executed: declined-objec | 1 | asinh.default |
| declined | declined-object: {"reason": "no scalar lowering for math.atan : (f32) -> f32 [as a mixed program: no | compiler authoring gap (host op not executed: declined-objec | 1 | atan.default |
| declined | declined-object: {"reason": "no lowering for [\"aten.atan2.default\"] %0=linalg.generic(?,?,?){index | compiler authoring gap (host op not executed: declined-objec | 1 | atan2.default |
| declined | declined-object: {"reason": "no lowering for [\"aten.atan2.out\"] %0=linalg.generic(?,?,?){indexing_ | compiler authoring gap (host op not executed: declined-objec | 1 | atan2.out |
| declined | declined-object: {"reason": "no scalar lowering for math.atanh : (f32) -> f32 [as a mixed program: n | compiler authoring gap (host op not executed: declined-objec | 1 | atanh.default |
| wrong | HOST-ONLY overload emitted accelerator opcodes (retired 89, static 89) | compiler authoring gap (accelerator opcodes in a host op, or | 1 | bitwise_and.Scalar |
| declined | declined-object: {"reason": "no lowering for [\"aten.bitwise_and.Tensor\"] %0=linalg.generic(?,?,?){ | compiler authoring gap (host op not executed: declined-objec | 1 | bitwise_and.Tensor |
| declined | declined-object: {"reason": "no lowering for [\"aten.bitwise_or.Tensor\"] %0=linalg.generic(?,?,?){i | compiler authoring gap (host op not executed: declined-objec | 1 | bitwise_or.Tensor |
| declined | declined-object: {"reason": "no lowering for [\"aten.bitwise_xor.Tensor\"] %0=linalg.generic(?,?,?){ | compiler authoring gap (host op not executed: declined-objec | 1 | bitwise_xor.Tensor |
| declined | declined-object: {"reason": "no scalar lowering for math.ceil : (f32) -> f32 [as a mixed program: no | compiler authoring gap (host op not executed: declined-objec | 1 | ceil.default |
| declined | declined-object: {"reason": "no lowering for [\"aten.clamp.Tensor\"] %0=linalg.generic(?,?,?,?){inde | compiler authoring gap (host op not executed: declined-objec | 1 | clamp.Tensor |
| declined | declined-object: {"reason": "no scalar lowering for math.cos : (f32) -> f32 [as a mixed program: no  | compiler authoring gap (host op not executed: declined-objec | 1 | cos.default |
| declined | declined-object: {"reason": "no scalar lowering for math.cosh : (f32) -> f32 [as a mixed program: no | compiler authoring gap (host op not executed: declined-objec | 1 | cosh.default |
| declined | declined-object: {"reason": "no integer lowering for (i64) -> i64 body (%0: i64, %1: i64) live 0 lit | compiler authoring gap (host op not executed: declined-objec | 1 | div.Scalar_mode |
| declined | declined-object: {"reason": "no lowering for [\"aten.div.Tensor\"] %0=linalg.generic(?,?,?){indexing | compiler authoring gap (host op not executed: declined-objec | 1 | div.Tensor |
| declined | declined-object: {"reason": "no lowering for [\"aten.div.Tensor_mode\"] %0=linalg.generic(?,?,?){ind | compiler authoring gap (host op not executed: declined-objec | 1 | div.Tensor_mode |
| declined | declined-object: {"reason": "no lowering for [\"aten.embedding.default\"] %0=linalg.generic(?,?){ind | compiler authoring gap (host op not executed: declined-objec | 1 | embedding.default |
| declined | declined-object: {"reason": "no lowering for [\"aten.embedding_dense_backward.default\"] %0=scf.for( | compiler authoring gap (host op not executed: declined-objec | 1 | embedding_dense_backward.default |
| declined | declined-object: {"reason": "no lowering for [\"aten.eq.Scalar\"] %0=linalg.generic(?,?,?){indexing_ | compiler authoring gap (host op not executed: declined-objec | 1 | eq.Scalar |
| declined | declined-object: {"reason": "no lowering for [\"aten.eq.Tensor\"] %0=linalg.generic(?,?,?){indexing_ | compiler authoring gap (host op not executed: declined-objec | 1 | eq.Tensor |
| declined | declined-object: {"reason": "no scalar lowering for math.floor : (f32) -> f32 [as a mixed program: n | compiler authoring gap (host op not executed: declined-objec | 1 | floor.default |
| declined | declined-object: {"reason": "no lowering for [\"aten.fmod.Tensor\"] %0=linalg.generic(?,?,?){indexin | compiler authoring gap (host op not executed: declined-objec | 1 | fmod.Tensor |
| declined | declined-object: {"reason": "no lowering for [\"aten.gather.default\"] %0=linalg.generic(?,?){indexi | compiler authoring gap (host op not executed: declined-objec | 1 | gather.default |
| declined | declined-object: {"reason": "no lowering for [\"aten.ge.Scalar\"] %0=linalg.generic(?,?,?){indexing_ | compiler authoring gap (host op not executed: declined-objec | 1 | ge.Scalar |
| declined | declined-object: {"reason": "no lowering for [\"aten.ge.Tensor\"] %0=linalg.generic(?,?,?){indexing_ | compiler authoring gap (host op not executed: declined-objec | 1 | ge.Tensor |
| declined | declined-object: {"reason": "no lowering for [\"aten.grid_sampler_2d.default\"] %0=arith.sitofp(?):f | compiler authoring gap (host op not executed: declined-objec | 1 | grid_sampler_2d.default |
| declined | declined-object: {"reason": "no lowering for [\"aten.gt.Scalar\"] %0=linalg.generic(?,?,?){indexing_ | compiler authoring gap (host op not executed: declined-objec | 1 | gt.Scalar |
| declined | declined-object: {"reason": "no lowering for [\"aten.gt.Tensor\"] %0=linalg.generic(?,?,?){indexing_ | compiler authoring gap (host op not executed: declined-objec | 1 | gt.Tensor |
| declined | declined-object: {"reason": "no lowering for [\"aten.index.Tensor\"] %0=linalg.generic(?,?){indexing | compiler authoring gap (host op not executed: declined-objec | 1 | index.Tensor |
| declined | declined-object: {"reason": "no lowering for [\"aten.index_put.default\"] %0=scf.for(?,?,?,?):tensor | compiler authoring gap (host op not executed: declined-objec | 1 | index_put.default |
| declined | declined-object: {"reason": "no lowering for [\"aten.index_select.default\"] %0=linalg.generic(?,?){ | compiler authoring gap (host op not executed: declined-objec | 1 | index_select.default |
| declined | declined-object: {"reason": "no lowering for [\"aten.isinf.default\"] %0=linalg.generic(?,?,?){index | compiler authoring gap (host op not executed: declined-objec | 1 | isinf.default |
| declined | declined-object: {"reason": "no lowering for [\"aten.isnan.default\"] %0=linalg.generic(?,?){indexin | compiler authoring gap (host op not executed: declined-objec | 1 | isnan.default |
| declined | declined-object: {"reason": "no lowering for [\"aten.le.Scalar\"] %0=linalg.generic(?,?,?){indexing_ | compiler authoring gap (host op not executed: declined-objec | 1 | le.Scalar |
| declined | declined-object: {"reason": "no lowering for [\"aten.le.Tensor\"] %0=linalg.generic(?,?,?){indexing_ | compiler authoring gap (host op not executed: declined-objec | 1 | le.Tensor |
| declined | declined-object: {"reason": "no lowering for [\"aten.leaky_relu.default\"] %0=linalg.generic(?,?,?){ | compiler authoring gap (host op not executed: declined-objec | 1 | leaky_relu.default |
| declined | declined-object: {"reason": "no scalar lowering for math.log : (f32) -> f32 [as a mixed program: no  | compiler authoring gap (host op not executed: declined-objec | 1 | log.default |
| declined | declined-object: {"reason": "no scalar lowering for math.log10 : (f32) -> f32 [as a mixed program: n | compiler authoring gap (host op not executed: declined-objec | 1 | log10.default |
| declined | declined-object: {"reason": "no scalar lowering for math.log1p : (f32) -> f32 [as a mixed program: n | compiler authoring gap (host op not executed: declined-objec | 1 | log1p.default |
| declined | declined-object: {"reason": "no scalar lowering for math.log2 : (f32) -> f32 [as a mixed program: no | compiler authoring gap (host op not executed: declined-objec | 1 | log2.default |
| declined | declined-object: {"reason": "no lowering for [\"aten.logical_and.default\"] %0=linalg.generic(?,?,?) | compiler authoring gap (host op not executed: declined-objec | 1 | logical_and.default |
| wrong | HOST-ONLY overload emitted accelerator opcodes (retired 31, static 31) | compiler authoring gap (accelerator opcodes in a host op, or | 1 | logical_not.default |
| declined | declined-object: {"reason": "no lowering for [\"aten.logical_or.default\"] %0=linalg.generic(?,?,?){ | compiler authoring gap (host op not executed: declined-objec | 1 | logical_or.default |
| declined | declined-object: {"reason": "no lowering for [\"aten.logical_xor.default\"] %0=linalg.generic(?,?,?) | compiler authoring gap (host op not executed: declined-objec | 1 | logical_xor.default |
| declined | declined-object: {"reason": "no lowering for [\"aten.lt.Scalar\"] %0=linalg.generic(?,?,?){indexing_ | compiler authoring gap (host op not executed: declined-objec | 1 | lt.Scalar |
| declined | declined-object: {"reason": "no lowering for [\"aten.lt.Tensor\"] %0=linalg.generic(?,?,?){indexing_ | compiler authoring gap (host op not executed: declined-objec | 1 | lt.Tensor |
| declined | declined-object: {"reason": "no lowering for [\"aten.masked_scatter.default\"] %0=tensor.dim(?,?):in | compiler authoring gap (host op not executed: declined-objec | 1 | masked_scatter.default |
| declined | declined-object: {"reason": "no lowering for [\"aten.max.dim\"] %0 %1=linalg.generic(?,?,?){indexing | compiler authoring gap (host op not executed: declined-objec | 1 | max.dim |
| declined | declined-object: {"reason": "no lowering for [\"aten.max_pool2d_with_indices.default\"] %0 %1=linalg | compiler authoring gap (host op not executed: declined-objec | 1 | max_pool2d_with_indices.default |
| declined | declined-object: {"reason": "no lowering for [\"aten.max_pool2d_with_indices_backward.default\"] %0= | compiler authoring gap (host op not executed: declined-objec | 1 | max_pool2d_with_indices_backward.default |
| declined | declined-object: {"reason": "no lowering for [\"aten.max_pool3d_with_indices.default\"] %0 %1=linalg | compiler authoring gap (host op not executed: declined-objec | 1 | max_pool3d_with_indices.default |
| declined | declined-object: {"reason": "no lowering for [\"aten.maximum.default\"] %0=linalg.generic(?,?,?){ind | compiler authoring gap (host op not executed: declined-objec | 1 | maximum.default |
| declined | declined-object: {"reason": "no lowering for [\"aten.min.dim\"] %0 %1=linalg.generic(?,?,?){indexing | compiler authoring gap (host op not executed: declined-objec | 1 | min.dim |
| declined | declined-object: {"reason": "no lowering for [\"aten.minimum.default\"] %0=linalg.generic(?,?,?){ind | compiler authoring gap (host op not executed: declined-objec | 1 | minimum.default |
| wrong | out0[f32]: max_abs_err=0.00625001 | compiler authoring gap (accelerator opcodes in a host op, or | 1 | mul.Tensor |
| declined | declined-object: {"reason": "no lowering for [\"aten.native_dropout.default\"] %0=ml_program.global_ | compiler authoring gap (host op not executed: declined-objec | 1 | native_dropout.default |
| declined | declined-object: {"reason": "no lowering for [\"aten.native_group_norm.default\"] %0 %1=linalg.gener | compiler authoring gap (host op not executed: declined-objec | 1 | native_group_norm.default |
| declined | declined-object: {"reason": "no lowering for elementwise (f32) -> f32 body [arith.bitcast:i32; arith | compiler authoring gap (host op not executed: declined-objec | 1 | native_group_norm_backward.default |
| declined | declined-object: {"reason": "no lowering for [\"aten.native_layer_norm.default\"] %0 %1=linalg.gener | compiler authoring gap (host op not executed: declined-objec | 1 | native_layer_norm.default |
| declined | declined-object: {"reason": "no lowering for [\"aten.view.default\",\"aten.slice.Tensor\",\"aten.cat | compiler authoring gap (host op not executed: declined-objec | 1 | native_layer_norm_backward.default |
| declined | declined-object: {"reason": "no lowering for [\"aten.ne.Scalar\"] %0=linalg.generic(?,?,?){indexing_ | compiler authoring gap (host op not executed: declined-objec | 1 | ne.Scalar |
| declined | declined-object: {"reason": "no lowering for [\"aten.ne.Tensor\"] %0=linalg.generic(?,?,?){indexing_ | compiler authoring gap (host op not executed: declined-objec | 1 | ne.Tensor |
| declined | declined-object: {"reason": "no lowering for [\"aten.nonzero.default\",\"aten.sym_size.int\"] %0=scf | compiler authoring gap (host op not executed: declined-objec | 1 | nonzero.default |
| declined | declined-object: {"reason": "no scalar lowering for math.powf : (f32,f32) -> f32 [as a mixed program | compiler authoring gap (host op not executed: declined-objec | 1 | pow.Scalar |
| wrong | out0[f32]: max_abs_err=1.07812 | compiler authoring gap (accelerator opcodes in a host op, or | 1 | pow.Tensor_Scalar |
| declined | declined-object: {"reason": "no lowering for [\"aten.pow.Tensor_Tensor\"] %0=linalg.generic(?,?,?){i | compiler authoring gap (host op not executed: declined-objec | 1 | pow.Tensor_Tensor |
| declined | declined-object: {"reason": "no lowering for [\"aten.prod.default\"] %0=linalg.reduce(?,?){dimension | compiler authoring gap (host op not executed: declined-objec | 1 | prod.default |
| declined | declined-object: {"reason": "no lowering for [\"aten.prod.dim_int\"] %0=linalg.reduce(?,?){dimension | compiler authoring gap (host op not executed: declined-objec | 1 | prod.dim_int |
| declined | declined-object: {"reason": "no lowering for [\"aten.rand.default\"] %0=ml_program.global_load(){glo | compiler authoring gap (host op not executed: declined-objec | 1 | rand.default |
| declined | declined-object: {"reason": "no lowering for [\"aten.randn.default\"] %0=ml_program.global_load(){gl | compiler authoring gap (host op not executed: declined-objec | 1 | randn.default |
| declined | declined-object: {"reason": "no lowering for [\"aten.randperm.default\"] %0=ml_program.global_load() | compiler authoring gap (host op not executed: declined-objec | 1 | randperm.default |
| declined | declined-object: {"reason": "no lowering for [\"aten.remainder.Tensor\"] %0=linalg.generic(?,?,?){in | compiler authoring gap (host op not executed: declined-objec | 1 | remainder.Tensor |
| wrong | N kernel outputs, N reference outputs | compiler authoring gap (accelerator opcodes in a host op, or | 1 | resize_.default |
| declined | declined-object: {"reason": "no scalar lowering for math.roundeven : (f32) -> f32 [as a mixed progra | compiler authoring gap (host op not executed: declined-objec | 1 | round.default |
| declined | declined-object: {"reason": "no lowering for [\"aten.scatter.src\"] %0=linalg.generic(?){indexing_ma | compiler authoring gap (host op not executed: declined-objec | 1 | scatter.src |
| declined | declined-object: {"reason": "no lowering for [\"aten.scatter.value\"] %0=linalg.generic(?){indexing_ | compiler authoring gap (host op not executed: declined-objec | 1 | scatter.value |
| declined | declined-object: {"reason": "no lowering for [\"aten.scatter_add.default\"] %0=linalg.generic(?){ind | compiler authoring gap (host op not executed: declined-objec | 1 | scatter_add.default |
| declined | declined-object: {"reason": "no lowering for [\"aten.scatter_reduce.two\"] %0=linalg.generic(?){inde | compiler authoring gap (host op not executed: declined-objec | 1 | scatter_reduce.two |
| declined | declined-object: {"reason": "no scalar lowering for math.sin : (f32) -> f32 [as a mixed program: no  | compiler authoring gap (host op not executed: declined-objec | 1 | sin.default |
| declined | declined-object: {"reason": "no scalar lowering for math.sinh : (f32) -> f32 [as a mixed program: no | compiler authoring gap (host op not executed: declined-objec | 1 | sinh.default |
| declined | declined-object: {"reason": "no lowering for [\"aten.sort.default\"] %0=linalg.generic(?){indexing_m | compiler authoring gap (host op not executed: declined-objec | 1 | sort.default |
| declined | declined-object: {"reason": "no scalar lowering for math.sqrt : (f32) -> f32 [as a mixed program: no | compiler authoring gap (host op not executed: declined-objec | 1 | sqrt.default |
| declined | declined-object: {"reason": "no scalar lowering for math.tan : (f32) -> f32 [as a mixed program: no  | compiler authoring gap (host op not executed: declined-objec | 1 | tan.default |
| declined | declined-object: {"reason": "no scalar lowering for math.tanh : (f32) -> f32 [as a mixed program: no | compiler authoring gap (host op not executed: declined-objec | 1 | tanh.default |
| declined | declined-object: {"reason": "no lowering for [\"aten.topk.default\"] %0=linalg.generic(?){indexing_m | compiler authoring gap (host op not executed: declined-objec | 1 | topk.default |
| declined | declined-object: {"reason": "no scalar lowering for math.trunc : (f32) -> f32 [as a mixed program: n | compiler authoring gap (host op not executed: declined-objec | 1 | trunc.default |
| declined | declined-object: {"reason": "no lowering for [\"aten.upsample_bilinear2d.vec\"] %0=linalg.generic(?) | compiler authoring gap (host op not executed: declined-objec | 1 | upsample_bilinear2d.vec |
| wrong | out0[f32]: max_abs_err=0.05875 | compiler authoring gap (accelerator opcodes in a host op, or | 1 | var.correction |
| wrong | out0[f32]: max_abs_err=0.015 | compiler authoring gap (accelerator opcodes in a host op, or | 1 | var.dim |
| declined | declined-object: {"reason": "no lowering for [\"aten.where.self\"] %0=linalg.generic(?,?,?,?){indexi | compiler authoring gap (host op not executed: declined-objec | 1 | where.self |

## 5. Failing corpus capsules (first 80)

| group | capsule | outcome | category | plane | tier | fix class |
|---|---|---|---|---|---|---|
| core | SY_act_act_i8_aligned | fail | tool_crash | spike | L2 | compiler authoring gap |
| core | SY_act_act_i8_decode | fail | tool_crash | spike | L2 | compiler authoring gap |
| core | SY_act_act_i8_k_tail | fail | tool_crash | spike | L2 | compiler authoring gap |
| core | SY_contraction_convolution_backward_i8_aligned | fail | functional_mismatch | spike | L2 | compiler authoring gap |
| core | SY_contraction_convolution_backward_i8_partial | fail | functional_mismatch | spike | L2 | compiler authoring gap |
| core | SY_contraction_convolution_backward_i8_sub_tile | fail | functional_mismatch | spike | L2 | compiler authoring gap |
| core | SY_elementwise_map_cast_widen_i8_aligned | fail | tool_crash | spike | L2 | compiler authoring gap |
| core | SY_elementwise_map_cast_widen_i8_partial | fail | tool_crash | spike | L2 | compiler authoring gap |
| core | SY_elementwise_map_cast_widen_i8_sub_tile | fail | tool_crash | spike | L2 | compiler authoring gap |
| core | SY_elementwise_map_relu_i8_aligned | fail | tool_crash | spike | L2 | compiler authoring gap |
| core | SY_elementwise_map_relu_i8_partial | fail | tool_crash | spike | L2 | compiler authoring gap |
| core | SY_elementwise_map_relu_i8_sub_tile | fail | tool_crash | spike | L2 | compiler authoring gap |
| core | SY_elementwise_map_scalar_add_i8_aligned | fail | tool_crash | spike | L2 | compiler authoring gap |
| core | SY_elementwise_map_scalar_add_i8_partial | fail | tool_crash | spike | L2 | compiler authoring gap |
| core | SY_elementwise_map_scalar_add_i8_sub_tile | fail | tool_crash | spike | L2 | compiler authoring gap |
| core | SY_elementwise_map_scalar_mul_i8_aligned | fail | tool_crash | spike | L2 | compiler authoring gap |
| core | SY_elementwise_map_scalar_mul_i8_partial | fail | tool_crash | spike | L2 | compiler authoring gap |
| core | SY_elementwise_map_scalar_mul_i8_sub_tile | fail | tool_crash | spike | L2 | compiler authoring gap |
| core | SY_elementwise_map_scalar_neg_i8_aligned | fail | tool_crash | spike | L2 | compiler authoring gap |
| core | SY_elementwise_map_scalar_neg_i8_partial | fail | tool_crash | spike | L2 | compiler authoring gap |
| core | SY_elementwise_map_scalar_neg_i8_sub_tile | fail | tool_crash | spike | L2 | compiler authoring gap |
| core | SY_elementwise_map_scalar_sub_i8_aligned | fail | tool_crash | spike | L2 | compiler authoring gap |
| core | SY_elementwise_map_scalar_sub_i8_partial | fail | tool_crash | spike | L2 | compiler authoring gap |
| core | SY_elementwise_map_scalar_sub_i8_sub_tile | fail | tool_crash | spike | L2 | compiler authoring gap |
| core | SY_elementwise_map_tensor_sub_i8_aligned | fail | tool_crash | spike | L2 | compiler authoring gap |
| core | SY_elementwise_map_tensor_sub_i8_partial | fail | tool_crash | spike | L2 | compiler authoring gap |
| core | SY_elementwise_map_tensor_sub_i8_sub_tile | fail | tool_crash | spike | L2 | compiler authoring gap |
| core | SY_micro_model | unavailable | NOT_RUN_IS_NOT_PASS | candidate_model_execution |  | grader issue (not a pass, not a compiler fault: tier skipped/unavailable) |
| core | SY_reduction_cumsum_i8_aligned | fail | tool_crash | spike | L2 | compiler authoring gap |
| core | SY_reduction_cumsum_i8_partial | fail | tool_crash | spike | L2 | compiler authoring gap |
| core | SY_reduction_cumsum_i8_sub_tile | fail | tool_crash | spike | L2 | compiler authoring gap |
| core | SY_reduction_sum_i8_aligned | fail | tool_crash | spike | L2 | compiler authoring gap |
| core | SY_reduction_sum_i8_partial | fail | tool_crash | spike | L2 | compiler authoring gap |
| core | SY_reduction_sum_i8_sub_tile | fail | tool_crash | spike | L2 | compiler authoring gap |

Files: table.csv (per-op decision table), capsules.csv (per-capsule), summary-v2.tsv (grader rows).
