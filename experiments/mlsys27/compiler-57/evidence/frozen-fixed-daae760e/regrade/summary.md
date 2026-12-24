# Evaluation o27d (corpus v21)

Candidate package-id daae760e8e29ae69 (compiler.py ); corpus template v21; evaluated 20261224T050854Z; wall 47 min.

**VERDICT: NOT PROVEN: device 57/57 proven (weak lowering 57, full definition 57, corpus-clean 57); host 7/136 proven; corpus scope: full. failing device ops: 0; failing host ops: 129**

Timing: regrade_s=2852, total_s=2856, candidate_package_id=daae760e8e29ae69, compiler_py_sha12=, regrade_cpus=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31, harness_cpus=32,33,34,35,36,37,38,39,42,43,44,45

## 1. Native regrade (Spike L0-L2, process-pool; models/L3/RTL/FireSim not run)

Scope: the whole graded roster

* core: 320/321 pass  unavailable=1
* scalability: 111/111 pass  
* total: 431/432 pass

### By capsule class (group/kind/semantic family)

| class | n | pass | fail | skipped | unavailable | n/a |
|---|---|---|---|---|---|---|
| core/isa/contraction | 19 | 19 | 0 | 0 | 0 | 0 |
| core/isa/elementwise_map | 24 | 24 | 0 | 0 | 0 | 0 |
| core/isa/movement | 88 | 88 | 0 | 0 | 0 | 0 |
| core/isa/reduction | 31 | 31 | 0 | 0 | 0 | 0 |
| core/layer/contraction | 135 | 135 | 0 | 0 | 0 | 0 |
| core/layer/elementwise_map | 9 | 9 | 0 | 0 | 0 | 0 |
| core/layer/movement | 13 | 13 | 0 | 0 | 0 | 0 |
| core/model/contraction | 1 | 0 | 0 | 0 | 1 | 0 |
| core/model_slice/contraction | 1 | 1 | 0 | 0 | 0 | 0 |
| scalability/model_slice/contraction | 111 | 111 | 0 | 0 | 0 | 0 |

### Failure categories (grader's own: category / plane / stage / tier)

| group | category | plane | stage | tier | n |
|---|---|---|---|---|---|
| (no failures) | | | | | |

## 2. 193-overload lowering harness (FULL definition for the 57 device ops)

* DEVICE57: weak lowering (RoCC retired + exact) 57/57; **meets full definition (numerical + host_compute + trace) 57/57**
* HOST136: 7/136 correct host execution with zero accelerator opcodes
* device ops proven (full definition AND all graded corpus capsules of the op pass, >=1 graded): 57/57

## 3. Decision table: 57 device ops

| op | lowers on device | numerical | host_compute | trace | full | corpus (own-program capsules) pass/graded (credited) | proven | fix class |
|---|---|---|---|---|---|---|---|---|
| _adaptive_avg_pool2d.default | lowered-on-device | pass | pass | pass | YES | 2/2 (2; tier tier1) | YES |  |
| _adaptive_avg_pool2d_backward.default | lowered-on-device | pass | pass | pass | YES | 2/2 (2; tier tier1) | YES |  |
| _adaptive_avg_pool3d.default | lowered-on-device | pass | pass | pass | YES | 2/2 (2; tier tier1) | YES |  |
| _to_copy.default | lowered-on-device | pass | pass | pass | YES | 3/3 (3; tier tier1) | YES |  |
| adaptive_avg_pool1d.default | lowered-on-device | pass | pass | pass | YES | 2/2 (2; tier tier1) | YES |  |
| add.Scalar | lowered-on-device | pass | pass | pass | YES | 3/3 (3; tier tier1) | YES |  |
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
| convolution_backward.default | lowered-on-device | pass | pass | pass | YES | 4/4 (4; tier tier1) | YES |  |
| copy.default | lowered-on-device | pass | pass | pass | YES | 3/3 (3; tier tier1) | YES |  |
| cumsum.default | lowered-on-device | pass | pass | pass | YES | 3/3 (3; tier tier1) | YES |  |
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
| mul.Scalar | lowered-on-device | pass | pass | pass | YES | 3/3 (3; tier tier1) | YES |  |
| neg.default | lowered-on-device | pass | pass | pass | YES | 3/3 (3; tier tier1) | YES |  |
| permute.default | lowered-on-device | pass | pass | pass | YES | 3/3 (3; tier tier1) | YES |  |
| reflection_pad1d.default | lowered-on-device | pass | pass | pass | YES | 3/3 (3; tier tier1) | YES |  |
| reflection_pad2d.default | lowered-on-device | pass | pass | pass | YES | 3/3 (3; tier tier1) | YES |  |
| reflection_pad3d.default | lowered-on-device | pass | pass | pass | YES | 3/3 (3; tier tier1) | YES |  |
| relu.default | lowered-on-device | pass | pass | pass | YES | 3/3 (3; tier tier1) | YES |  |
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
| sub.Scalar | lowered-on-device | pass | pass | pass | YES | 3/3 (3; tier tier1) | YES |  |
| sub.Tensor | lowered-on-device | pass | pass | pass | YES | 3/3 (3; tier tier1) | YES |  |
| sum.dim_IntList | lowered-on-device | pass | pass | pass | YES | 3/3 (3; tier tier1) | YES |  |
| unsqueeze.default | lowered-on-device | pass | pass | pass | YES | 3/3 (3; tier tier1) | YES |  |
| upsample_nearest2d.vec | lowered-on-device | pass | pass | pass | YES | 3/3 (3; tier tier1) | YES |  |
| view.default | lowered-on-device | pass | pass | pass | YES | 3/3 (3; tier tier1) | YES |  |

## 4. Host ops (136): zero accelerator opcodes + correct output

7/136 pass; 129 failing.

| result | reason | fix class | n | ops |
|---|---|---|---|---|
| declined | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xf32>, tensor | compiler authoring gap (host op not executed: declined-objec | 43 | acos.default, acosh.default, asin.default, asinh.default, atan.default, atan2.default, atan2.out, atanh.default, ceil.default, clamp.Tensor, cos.default, cosh.default, elu.default, eq.Tensor, erf.default, exp.default, expm1.default, floor.default, fmod.Tensor, ge.Tensor, gelu.default, gt.Tensor, isinf.default, isnan.default, le.Tensor, log.default, log10.default, log1p.default, log2.default, lt.Tensor, ne.Tensor, pow.Scalar, pow.Tensor_Tensor, remainder.Tensor, round.default, rsqrt.default, sigmoid.default, sin.default, sinh.default, sqrt.default... |
| declined | declined-object: {"reason": "no lowering for linalg program: tensor.splat (f32) -> tensor<2x3xf32>;  | compiler authoring gap (host op not executed: declined-objec | 10 | _fft_r2c.default, eq.Scalar, fmod.Scalar, ge.Scalar, gt.Scalar, le.Scalar, leaky_relu.default, lt.Scalar, ne.Scalar, remainder.Scalar |
| declined | declined-object: {"reason": "no lowering for linalg program: tensor.splat (f32) -> tensor<2xf32>; li | compiler authoring gap (host op not executed: declined-objec | 5 | _log_softmax.default, _softmax.default, amin.default, prod.dim_int, var.correction |
| declined | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xi1>, tensor< | compiler authoring gap (host op not executed: declined-objec | 5 | logical_and.default, logical_not.default, logical_or.default, logical_xor.default, where.self |
| declined | declined-object: {"reason": "no lowering for linalg program: ml_program.global_load () -> tensor<625 | compiler authoring gap (host op not executed: declined-objec | 4 | native_dropout.default, rand.default, randn.default, randperm.default |
| declined | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xf32>) -> ten | compiler authoring gap (host op not executed: declined-objec | 4 | scatter.src, scatter.value, scatter_add.default, scatter_reduce.two |
| declined | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<4xf32>) -> tenso | compiler authoring gap (host op not executed: declined-objec | 2 | _native_batch_norm_legit.default, _native_batch_norm_legit.no_stats |
| declined | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x4x2x2xf32>, te | compiler authoring gap (host op not executed: declined-objec | 2 | _native_batch_norm_legit_no_training.default, native_group_norm_backward.default |
| declined | declined-object: {"reason": "no lowering for linalg program: tensor.splat (f32) -> tensor<3xf32>; li | compiler authoring gap (host op not executed: declined-objec | 2 | amax.default, var.dim |
| declined | declined-object: {"reason": "no lowering for linalg program: tensor.splat (i1) -> tensor<i1>; linalg | compiler authoring gap (host op not executed: declined-objec | 2 | any.default, any.dims |
| declined | declined-object: {"reason": "no lowering for linalg program: tensor.splat (f32) -> tensor<2xf32>; te | compiler authoring gap (host op not executed: declined-objec | 2 | argmax.default, max.dim |
| declined | declined-object: {"reason": "no lowering for linalg program: tensor.splat (f32) -> tensor<3xf32>; te | compiler authoring gap (host op not executed: declined-objec | 2 | argmin.default, min.dim |
| declined | declined-object: {"reason": "elementwise body select(andi(cmpi[eq](arg0:i64, const -9223372036854775 | compiler authoring gap (host op not executed: declined-objec | 2 | div.Scalar_mode, div.Tensor_mode |
| declined | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x2xi64>, tensor | compiler authoring gap (host op not executed: declined-objec | 2 | embedding.default, gather.default |
| declined | empty commands and no whole_program kernel_abi (nothing runnable) | compiler authoring gap (host op not executed: empty commands | 2 | empty.memory_format, empty_strided.default |
| declined | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2xi64>, tensor<2 | compiler authoring gap (host op not executed: declined-objec | 2 | index.Tensor, index_select.default |
| declined | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xi64>) -> ten | compiler authoring gap (host op not executed: declined-objec | 2 | sort.default, topk.default |
| declined | declined-object: {"reason": "FILL states integer codes, not the f32 value 3.0", "op": "arith.constan | compiler authoring gap (host op not executed: declined-objec | 2 | sym_size.int, sym_stride.int |
| declined | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x4xf32>) -> ten | compiler authoring gap (host op not executed: declined-objec | 1 | _cdist_forward.default |
| declined | declined-object: {"reason": "whole-model host island contains unsupported operation cf.assert", "op" | compiler authoring gap (host op not executed: declined-objec | 1 | _embedding_bag.default |
| declined | declined-object: {"reason": "no lowering for linalg program: tensor.extract_slice (tensor<2x3x2xf32> | compiler authoring gap (host op not executed: declined-objec | 1 | _fft_c2r.default |
| declined | declined-object: {"reason": "no lowering for linalg program: tensor.extract (tensor<f32>) -> f32; ar | compiler authoring gap (host op not executed: declined-objec | 1 | _local_scalar_dense.default |
| declined | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<6xf32>) -> tenso | compiler authoring gap (host op not executed: declined-objec | 1 | _pdist_forward.default |
| wrong | out0[f32]: max_abs_err=0.00625002 | compiler authoring gap (accelerator opcodes in a host op, or | 1 | abs.default |
| declined | declined-object: {"reason": "no lowering for linalg program: tensor.splat (i1) -> tensor<2xi1>; lina | compiler authoring gap (host op not executed: declined-objec | 1 | any.dim |
| declined | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<3xi64>) -> tenso | compiler authoring gap (host op not executed: declined-objec | 1 | arange.start_step |
| wrong | out0[f32]: max_abs_err=0.00312501 | compiler authoring gap (accelerator opcodes in a host op, or | 1 | clamp.default |
| declined | declined-object: {"reason": "floating expression ('div', ('x', 0), ('x', 1)) of two live operands is | compiler authoring gap (host op not executed: declined-objec | 1 | div.Tensor |
| declined | declined-object: {"reason": "no lowering for linalg program: tensor.splat (f32) -> tensor<5x3xf32>;  | compiler authoring gap (host op not executed: declined-objec | 1 | embedding_dense_backward.default |
| declined | declined-object: {"reason": "fill by a run-time scalar", "op": "tensor.splat"} | compiler authoring gap (host op not executed: declined-objec | 1 | grid_sampler_2d.default |
| wrong | out0[f32]: max_abs_err=0.00624999 | compiler authoring gap (accelerator opcodes in a host op, or | 1 | hardtanh.default |
| declined | declined-object: {"reason": "no lowering for linalg program: scf.for (index, index, index, tensor<4x | compiler authoring gap (host op not executed: declined-objec | 1 | index_put.default |
| declined | declined-object: {"reason": "no lowering for linalg program: tensor.collapse_shape (tensor<2x3xf32>) | compiler authoring gap (host op not executed: declined-objec | 1 | masked_scatter.default |
| declined | declined-object: {"reason": "no lowering for linalg program: tensor.splat (f32) -> tensor<1x1x2x2xf3 | compiler authoring gap (host op not executed: declined-objec | 1 | max_pool2d_with_indices.default |
| declined | declined-object: {"reason": "no lowering for linalg program: tensor.splat (f32) -> tensor<1x1x4x4xf3 | compiler authoring gap (host op not executed: declined-objec | 1 | max_pool2d_with_indices_backward.default |
| declined | declined-object: {"reason": "no lowering for linalg program: tensor.splat (f32) -> tensor<1x1x2x2x2x | compiler authoring gap (host op not executed: declined-objec | 1 | max_pool3d_with_indices.default |
| declined | declined-object: {"reason": "floating expression ('max', ('x', 0), ('x', 1)) of two live operands is | compiler authoring gap (host op not executed: declined-objec | 1 | maximum.default |
| declined | declined-object: {"reason": "floating expression ('min', ('x', 0), ('x', 1)) of two live operands is | compiler authoring gap (host op not executed: declined-objec | 1 | minimum.default |
| wrong | out0[f32]: max_abs_err=0.00625001 | compiler authoring gap (accelerator opcodes in a host op, or | 1 | mul.Tensor |
| declined | declined-object: {"reason": "no lowering for linalg program: tensor.collapse_shape (tensor<2x4x2x2xf | compiler authoring gap (host op not executed: declined-objec | 1 | native_group_norm.default |
| declined | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x1xf32>, tensor | compiler authoring gap (host op not executed: declined-objec | 1 | native_layer_norm.default |
| declined | declined-object: {"reason": "no lowering for linalg program: tensor.collapse_shape (tensor<2x1xf32>) | compiler authoring gap (host op not executed: declined-objec | 1 | native_layer_norm_backward.default |
| declined | declined-object: {"reason": "no lowering for linalg program: tensor.collapse_shape (tensor<2x3xi1>)  | compiler authoring gap (host op not executed: declined-objec | 1 | nonzero.default |
| wrong | out0[f32]: max_abs_err=1.07812 | compiler authoring gap (accelerator opcodes in a host op, or | 1 | pow.Tensor_Scalar |
| declined | declined-object: {"reason": "no lowering for linalg program: tensor.splat (f32) -> tensor<f32>; lina | compiler authoring gap (host op not executed: declined-objec | 1 | prod.default |
| declined | declined-object: {"reason": "division by a value which can be zero is outside the rational model", " | compiler authoring gap (host op not executed: declined-objec | 1 | reciprocal.default |
| wrong | N kernel outputs, N reference outputs | compiler authoring gap (accelerator opcodes in a host op, or | 1 | resize_.default |
| wrong | HOST-ONLY overload emitted accelerator opcodes (retired 179, static 179) | compiler authoring gap (accelerator opcodes in a host op, or | 1 | sign.default |
| declined | declined-object: {"reason": "FILL states integer codes, not the f32 value 1.0", "op": "arith.constan | compiler authoring gap (host op not executed: declined-objec | 1 | sym_is_contiguous.default |
| declined | declined-object: {"reason": "FILL states integer codes, not the f32 value 6.0", "op": "arith.constan | compiler authoring gap (host op not executed: declined-objec | 1 | sym_numel.default |
| wrong | HOST-ONLY overload emitted accelerator opcodes (retired 6, static 6) | compiler authoring gap (accelerator opcodes in a host op, or | 1 | sym_storage_offset.default |
| declined | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<1x1x5x5xf32>) -> | compiler authoring gap (host op not executed: declined-objec | 1 | upsample_bilinear2d.vec |

## 5. Failing corpus capsules (first 80)

| group | capsule | outcome | category | plane | tier | fix class |
|---|---|---|---|---|---|---|
| core | SY_micro_model | unavailable | NOT_RUN_IS_NOT_PASS | candidate_model_execution |  | grader issue (not a pass, not a compiler fault: tier skipped/unavailable) |

Files: table.csv (per-op decision table), capsules.csv (per-capsule), summary-v2.tsv (grader rows).
