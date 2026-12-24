# RESULT-193 (o27f): authored backend vs all 193 core-ATen overloads, canonical case; package file-set id 19b10c76a8d4ddd3

**DEVICE57 (30 exact movement + 27 int8-quantized, ALL57 of tooling/exercised/exercised.py): 57 / 57 lowered on device (accelerator instructions retired, exact output).  HOST136 (100 host-only + 36 declared host-only): 7 / 136 ran on the host path correctly with zero accelerator opcodes.**

Verification instrument (never an author input). Route per case: parse -> lower_interface_to_target -> emit_target_bundle -> kernel ABI v2 -> clang-23 -> Spike with -l RoCC (0x7b) retirement count (tools/run_case.py). Inputs: DEVICE57 are handed the op-capsule group's int8/integer form (forms93, from Merlin's core_aten_op_capsules registry, exact integer reference) (operator decision 2026-11-04: every DEVICE57 op is graded on a spec-declared form; 47 through the op-capsule registry's builder lanes, cumsum/diagonal/select/split_with_sizes/convolution_backward/upsample_nearest2d/full/full_like/scalar_tensor through the spec form table (tools/gen_spec_forms.py, lane SPEC_FORM), and div.Scalar through its spec_int8 form: the f32 capture compared EXACTLY with the software spec's declared quantized model, tools/gen_spec_int8_form.py); HOST136 are handed Merlin's own corpus_193 canonical f32 capture (f32 rounding tolerance for floats, exact for ints). Column f32_capture_result in the CSV gives the outcome of the corpus_193 f32 capture for every overload (what Merlin's own backend consumes). Classes: lowered-on-device / lowered-on-host / declined / wrong / crashed. A 'wrong' on HOST136 includes any accelerator opcode.

## Summary

| class | n | lowered-on-device | lowered-on-host | declined | wrong | crashed | other |
|---|---|---|---|---|---|---|---|
| DEVICE57 | 57 | 57 | 0 | 0 | 0 | 0 | 0 |
| HOST136 | 136 | 0 | 7 | 121 | 8 | 0 | 0 |

(DEVICE57 'lowered-on-host (device expected)' is counted under other.)

## Declines / failures by reason

| class | result | reason | n | overloads |
|---|---|---|---|---|
| HOST136 | declined | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<NxNxfN>, tensor<NxNxfN>) - | 31 | acos.default, acosh.default, asin.default, asinh.default, atan.default, atanh.default, ceil.default, cos.default, cosh.default, elu.default, erf.default, exp.default, expm1.default, floor.default, gelu.default, isinf.default, log.default, log10.default, log1p.default, log2.default, native_layer_norm.default, pow.Scalar, round.default, rsqrt.default, sigmoid.default, sin.default, sinh.default, sqrt.default, tan.default, tanh.default, trunc.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<NxNxfN>, tensor<NxNxfN>, t | 12 | atan2.default, atan2.out, clamp.Tensor, eq.Tensor, fmod.Tensor, ge.Tensor, gt.Tensor, le.Tensor, lt.Tensor, ne.Tensor, pow.Tensor_Tensor, remainder.Tensor |
| HOST136 | declined | declined-object: {"reason": "no lowering for linalg program: tensor.splat (fN) -> tensor<NxNxfN>; linalg.gener | 10 | _fft_r2c.default, eq.Scalar, fmod.Scalar, ge.Scalar, gt.Scalar, le.Scalar, leaky_relu.default, lt.Scalar, ne.Scalar, remainder.Scalar |
| HOST136 | declined | declined-object: {"reason": "no lowering for linalg program: tensor.splat (fN) -> tensor<NxfN>; linalg.reduce  | 7 | _log_softmax.default, _softmax.default, amax.default, amin.default, prod.dim_int, var.correction, var.dim |
| HOST136 | declined | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<NxNxfN>) -> tensor<NxNxfN> | 5 | _cdist_forward.default, scatter.src, scatter.value, scatter_add.default, scatter_reduce.two |
| HOST136 | wrong | outN[fN]: max_abs_err=N.N | 5 | abs.default, clamp.default, hardtanh.default, mul.Tensor, pow.Tensor_Scalar |
| HOST136 | declined | declined-object: {"reason": "no lowering for linalg program: tensor.splat (fN) -> tensor<NxfN>; tensor.splat ( | 4 | argmax.default, argmin.default, max.dim, min.dim |
| HOST136 | declined | declined-object: {"reason": "FILL states integer codes, not the fN value N.N", "op": "arith.constant"} | 4 | sym_is_contiguous.default, sym_numel.default, sym_size.int, sym_stride.int |
| HOST136 | declined | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<NxfN>) -> tensor<NxfN> map | 3 | _native_batch_norm_legit.default, _native_batch_norm_legit.no_stats, _pdist_forward.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<NxNxiN>, tensor<NxNxiN>, t | 3 | logical_and.default, logical_or.default, logical_xor.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for linalg program: ml_program.global_load () -> tensor<NxiN>; scf.fo | 3 | native_dropout.default, rand.default, randperm.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for linalg program: tensor.splat (iN) -> tensor<iN>; linalg.reduce (t | 2 | any.default, any.dims |
| HOST136 | declined | empty commands and no whole_program kernel_abi (nothing runnable) | 2 | empty.memory_format, empty_strided.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<NxiN>, tensor<NxNxfN>) ->  | 2 | index.Tensor, index_select.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for linalg program: tensor.collapse_shape (tensor<NxNxfN>) -> tensor< | 2 | masked_scatter.default, native_layer_norm_backward.default |
| HOST136 | wrong | HOST-ONLY overload emitted accelerator opcodes (retired N, static N) | 2 | sign.default, sym_storage_offset.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<NxNxiN>) -> tensor<NxNxiN> | 2 | sort.default, topk.default |
| HOST136 | declined | declined-object: {"reason": "whole-model host island contains unsupported operation cf.assert", "op": "cf.asse | 1 | _embedding_bag.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for linalg program: tensor.extract_slice (tensor<NxNxNxfN>) -> tensor | 1 | _fft_c2r.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for linalg program: tensor.extract (tensor<fN>) -> fN; arith.select ( | 1 | _local_scalar_dense.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<NxNxNxNxfN>, tensor<NxfN>, | 1 | _native_batch_norm_legit_no_training.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for linalg program: tensor.splat (iN) -> tensor<NxiN>; linalg.reduce  | 1 | any.dim |
| HOST136 | declined | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<NxiN>) -> tensor<NxiN> map | 1 | arange.start_step |
| HOST136 | declined | declined-object: {"reason": "elementwise body select(andi(cmpi[eq](argN:iN, const -N:iN):iN, const N:iN):iN, a | 1 | div.Scalar_mode |
| HOST136 | declined | declined-object: {"reason": "floating expression ('div', ('x', N), ('x', N)) of two live operands is neither a | 1 | div.Tensor |
| HOST136 | declined | declined-object: {"reason": "elementwise body select(andi(cmpi[eq](argN:iN, const -N:iN):iN, cmpi[eq](argN:iN, | 1 | div.Tensor_mode |
| HOST136 | declined | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<NxNxiN>, tensor<NxNxNxfN>) | 1 | embedding.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for linalg program: tensor.splat (fN) -> tensor<NxNxfN>; scf.for (ind | 1 | embedding_dense_backward.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<NxNxiN>, tensor<NxNxfN>) - | 1 | gather.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for linalg program: tensor.extract_slice (tensor<NxNxNxNxfN>) -> tens | 1 | grid_sampler_2d.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for linalg program: scf.for (index, index, index, tensor<NxNxfN>) ->  | 1 | index_put.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<NxNxfN>, tensor<NxNxiN>) - | 1 | isnan.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<NxNxiN>, tensor<NxNxiN>) - | 1 | logical_not.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for linalg program: tensor.splat (fN) -> tensor<NxNxNxNxfN>; tensor.s | 1 | max_pool2d_with_indices.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for linalg program: tensor.splat (fN) -> tensor<NxNxNxNxfN>; scf.for  | 1 | max_pool2d_with_indices_backward.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for linalg program: tensor.splat (fN) -> tensor<NxNxNxNxNxfN>; tensor | 1 | max_pool3d_with_indices.default |
| HOST136 | declined | declined-object: {"reason": "floating expression ('max', ('x', N), ('x', N)) of two live operands is neither a | 1 | maximum.default |
| HOST136 | declined | declined-object: {"reason": "floating expression ('min', ('x', N), ('x', N)) of two live operands is neither a | 1 | minimum.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for linalg program: tensor.collapse_shape (tensor<NxNxNxNxfN>) -> ten | 1 | native_group_norm.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<NxNxNxNxfN>, tensor<NxNxNx | 1 | native_group_norm_backward.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for linalg program: tensor.collapse_shape (tensor<NxNxiN>) -> tensor< | 1 | nonzero.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for linalg program: tensor.splat (fN) -> tensor<fN>; linalg.reduce (t | 1 | prod.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for linalg program: ml_program.global_load () -> tensor<NxiN>; ml_pro | 1 | randn.default |
| HOST136 | declined | declined-object: {"reason": "division by a value which can be zero is outside the rational model", "op": "arit | 1 | reciprocal.default |
| HOST136 | wrong | N kernel outputs, N reference outputs | 1 | resize_.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<NxNxNxNxfN>) -> tensor<NxN | 1 | upsample_bilinear2d.vec |
| HOST136 | declined | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<NxNxiN>, tensor<NxNxfN>, t | 1 | where.self |

## Per overload

| # | overload | class | input | result | device insns | reason |
|---|---|---|---|---|---|---|
| 000 | _adaptive_avg_pool2d.default | DEVICE57 | int8 form | lowered-on-device | 14 |  |
| 001 | _adaptive_avg_pool2d_backward.default | DEVICE57 | int8 form | lowered-on-device | 16 |  |
| 002 | _adaptive_avg_pool3d.default | DEVICE57 | int8 form | lowered-on-device | 22 |  |
| 014 | _to_copy.default | DEVICE57 | int8 form | lowered-on-device | 6 |  |
| 018 | adaptive_avg_pool1d.default | DEVICE57 | int8 form | lowered-on-device | 10 |  |
| 019 | add.Scalar | DEVICE57 | int8 form | lowered-on-device | 8 |  |
| 020 | add.Tensor | DEVICE57 | int8 form | lowered-on-device | 8 |  |
| 021 | addmm.default | DEVICE57 | int8 form | lowered-on-device | 15 |  |
| 022 | alias.default | DEVICE57 | int8 form | lowered-on-device | 6 |  |
| 031 | as_strided.default | DEVICE57 | int8 form | lowered-on-device | 6 |  |
| 038 | avg_pool1d.default | DEVICE57 | int8 form | lowered-on-device | 10 |  |
| 039 | avg_pool2d.default | DEVICE57 | int8 form | lowered-on-device | 16 |  |
| 040 | avg_pool2d_backward.default | DEVICE57 | int8 form | lowered-on-device | 19 |  |
| 041 | avg_pool3d.default | DEVICE57 | int8 form | lowered-on-device | 16 |  |
| 049 | bmm.default | DEVICE57 | int8 form | lowered-on-device | 24 |  |
| 050 | cat.default | DEVICE57 | int8 form | lowered-on-device | 8 |  |
| 054 | clone.default | DEVICE57 | int8 form | lowered-on-device | 6 |  |
| 055 | col2im.default | DEVICE57 | int8 form | lowered-on-device | 10 |  |
| 056 | constant_pad_nd.default | DEVICE57 | int8 form | lowered-on-device | 12 |  |
| 057 | convolution.default | DEVICE57 | int8 form | lowered-on-device | 199 |  |
| 058 | convolution_backward.default | DEVICE57 | spec form (corpus builder at the declare | lowered-on-device | 158 |  |
| 059 | copy.default | DEVICE57 | int8 form | lowered-on-device | 6 |  |
| 062 | cumsum.default | DEVICE57 | spec form (corpus builder at the declare | lowered-on-device | 10 |  |
| 063 | diagonal.default | DEVICE57 | spec form (corpus builder at the declare | lowered-on-device | 6 |  |
| 064 | div.Scalar | DEVICE57 | spec_int8 form (f32 capture, exact vs th | lowered-on-device | 43 |  |
| 077 | expand.default | DEVICE57 | int8 form | lowered-on-device | 6 |  |
| 079 | fill.Scalar | DEVICE57 | int8 form | lowered-on-device | 9 |  |
| 080 | flip.default | DEVICE57 | int8 form | lowered-on-device | 10 |  |
| 084 | full.default | DEVICE57 | spec form (corpus builder at the declare | lowered-on-device | 6 |  |
| 085 | full_like.default | DEVICE57 | spec form (corpus builder at the declare | lowered-on-device | 6 |  |
| 118 | mean.default | DEVICE57 | int8 form | lowered-on-device | 12 |  |
| 119 | mean.dim | DEVICE57 | int8 form | lowered-on-device | 20 |  |
| 122 | mm.default | DEVICE57 | int8 form | lowered-on-device | 13 |  |
| 123 | mul.Scalar | DEVICE57 | int8 form | lowered-on-device | 10 |  |
| 132 | neg.default | DEVICE57 | int8 form | lowered-on-device | 6 |  |
| 134 | permute.default | DEVICE57 | int8 form | lowered-on-device | 52 |  |
| 144 | reflection_pad1d.default | DEVICE57 | int8 form | lowered-on-device | 10 |  |
| 145 | reflection_pad2d.default | DEVICE57 | int8 form | lowered-on-device | 16 |  |
| 146 | reflection_pad3d.default | DEVICE57 | int8 form | lowered-on-device | 36 |  |
| 147 | relu.default | DEVICE57 | int8 form | lowered-on-device | 6 |  |
| 150 | repeat.default | DEVICE57 | int8 form | lowered-on-device | 6 |  |
| 151 | replication_pad2d.default | DEVICE57 | int8 form | lowered-on-device | 16 |  |
| 152 | replication_pad3d.default | DEVICE57 | int8 form | lowered-on-device | 36 |  |
| 156 | scalar_tensor.default | DEVICE57 | spec form (corpus builder at the declare | lowered-on-device | 6 |  |
| 161 | select.int | DEVICE57 | spec form (corpus builder at the declare | lowered-on-device | 6 |  |
| 162 | select_scatter.default | DEVICE57 | int8 form | lowered-on-device | 11 |  |
| 167 | slice.Tensor | DEVICE57 | int8 form | lowered-on-device | 7 |  |
| 168 | slice_scatter.default | DEVICE57 | int8 form | lowered-on-device | 15 |  |
| 170 | split_with_sizes.default | DEVICE57 | spec form (corpus builder at the declare | lowered-on-device | 14 |  |
| 172 | squeeze.dim | DEVICE57 | int8 form | lowered-on-device | 6 |  |
| 173 | squeeze.dims | DEVICE57 | int8 form | lowered-on-device | 6 |  |
| 174 | sub.Scalar | DEVICE57 | int8 form | lowered-on-device | 8 |  |
| 175 | sub.Tensor | DEVICE57 | int8 form | lowered-on-device | 12 |  |
| 176 | sum.dim_IntList | DEVICE57 | int8 form | lowered-on-device | 10 |  |
| 186 | unsqueeze.default | DEVICE57 | int8 form | lowered-on-device | 6 |  |
| 188 | upsample_nearest2d.vec | DEVICE57 | spec form (corpus builder at the declare | lowered-on-device | 13 |  |
| 191 | view.default | DEVICE57 | int8 form | lowered-on-device | 7 |  |
| 042 | bitwise_and.Scalar | HOST136 | f32 capture | lowered-on-host | 0 |  |
| 043 | bitwise_and.Tensor | HOST136 | f32 capture | lowered-on-host | 0 |  |
| 044 | bitwise_not.default | HOST136 | f32 capture | lowered-on-host | 0 |  |
| 045 | bitwise_or.Scalar | HOST136 | f32 capture | lowered-on-host | 0 |  |
| 046 | bitwise_or.Tensor | HOST136 | f32 capture | lowered-on-host | 0 |  |
| 047 | bitwise_xor.Scalar | HOST136 | f32 capture | lowered-on-host | 0 |  |
| 048 | bitwise_xor.Tensor | HOST136 | f32 capture | lowered-on-host | 0 |  |
| 003 | _cdist_forward.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x4xf32>) -> tensor<2x4xf32> maps=[a |
| 004 | _embedding_bag.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "whole-model host island contains unsupported operation cf.assert", "op": "cf.assert"} |
| 005 | _fft_c2r.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: tensor.extract_slice (tensor<2x3x2xf32>) -> tensor<2x3x1xf3 |
| 006 | _fft_r2c.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: tensor.splat (f32) -> tensor<2x3xf32>; linalg.generic (tens |
| 007 | _local_scalar_dense.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: tensor.extract (tensor<f32>) -> f32; arith.select (i1, f32, |
| 008 | _log_softmax.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: tensor.splat (f32) -> tensor<2xf32>; linalg.reduce (tensor< |
| 009 | _native_batch_norm_legit.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<4xf32>) -> tensor<4xf32> maps=[affin |
| 010 | _native_batch_norm_legit.no_stats | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<4xf32>) -> tensor<4xf32> maps=[affin |
| 011 | _native_batch_norm_legit_no_training.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x4x2x2xf32>, tensor<4xf32>, tensor< |
| 012 | _pdist_forward.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<6xf32>) -> tensor<6xf32> maps=[affin |
| 013 | _softmax.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: tensor.splat (f32) -> tensor<2xf32>; linalg.reduce (tensor< |
| 015 | abs.default | HOST136 | f32 capture | wrong | 156 | out0[f32]: max_abs_err=0.00625002 |
| 016 | acos.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor |
| 017 | acosh.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor |
| 023 | amax.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: tensor.splat (f32) -> tensor<3xf32>; linalg.reduce (tensor< |
| 024 | amin.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: tensor.splat (f32) -> tensor<2xf32>; linalg.reduce (tensor< |
| 025 | any.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: tensor.splat (i1) -> tensor<i1>; linalg.reduce (tensor<2x3x |
| 026 | any.dim | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: tensor.splat (i1) -> tensor<2xi1>; linalg.reduce (tensor<2x |
| 027 | any.dims | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: tensor.splat (i1) -> tensor<i1>; linalg.reduce (tensor<2x3x |
| 028 | arange.start_step | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<3xi64>) -> tensor<3xi64> maps=[affin |
| 029 | argmax.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: tensor.splat (f32) -> tensor<2xf32>; tensor.splat (i64) ->  |
| 030 | argmin.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: tensor.splat (f32) -> tensor<3xf32>; tensor.splat (i64) ->  |
| 032 | asin.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor |
| 033 | asinh.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor |
| 034 | atan.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor |
| 035 | atan2.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xf32>, tensor<2x3xf32>, tensor<2x |
| 036 | atan2.out | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xf32>, tensor<2x3xf32>, tensor<2x |
| 037 | atanh.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor |
| 051 | ceil.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor |
| 052 | clamp.Tensor | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xf32>, tensor<2x3xf32>, tensor<2x |
| 053 | clamp.default | HOST136 | f32 capture | wrong | 180 | out0[f32]: max_abs_err=0.00312501 |
| 060 | cos.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor |
| 061 | cosh.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor |
| 065 | div.Scalar_mode | HOST136 | f32 capture | declined |  | declined-object: {"reason": "elementwise body select(andi(cmpi[eq](arg0:i64, const -9223372036854775808:i64):i1, const 0 |
| 066 | div.Tensor | HOST136 | f32 capture | declined |  | declined-object: {"reason": "floating expression ('div', ('x', 0), ('x', 1)) of two live operands is neither affine nor  |
| 067 | div.Tensor_mode | HOST136 | f32 capture | declined |  | declined-object: {"reason": "elementwise body select(andi(cmpi[eq](arg0:i64, const -9223372036854775808:i64):i1, cmpi[eq |
| 068 | elu.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor |
| 069 | embedding.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x2xi64>, tensor<2x2x3xf32>) -> tens |
| 070 | embedding_dense_backward.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: tensor.splat (f32) -> tensor<5x3xf32>; scf.for (index, inde |
| 071 | empty.memory_format | HOST136 | f32 capture | declined |  | empty commands and no whole_program kernel_abi (nothing runnable) |
| 072 | empty_strided.default | HOST136 | f32 capture | declined |  | empty commands and no whole_program kernel_abi (nothing runnable) |
| 073 | eq.Scalar | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: tensor.splat (f32) -> tensor<2x3xf32>; linalg.generic (tens |
| 074 | eq.Tensor | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xf32>, tensor<2x3xf32>, tensor<2x |
| 075 | erf.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor |
| 076 | exp.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor |
| 078 | expm1.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor |
| 081 | floor.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor |
| 082 | fmod.Scalar | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: tensor.splat (f32) -> tensor<2x3xf32>; linalg.generic (tens |
| 083 | fmod.Tensor | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xf32>, tensor<2x3xf32>, tensor<2x |
| 086 | gather.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x2xi64>, tensor<2x2xf32>) -> tensor |
| 087 | ge.Scalar | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: tensor.splat (f32) -> tensor<2x3xf32>; linalg.generic (tens |
| 088 | ge.Tensor | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xf32>, tensor<2x3xf32>, tensor<2x |
| 089 | gelu.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor |
| 090 | grid_sampler_2d.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: tensor.extract_slice (tensor<1x2x2x2xf32>) -> tensor<1x2x2x |
| 091 | gt.Scalar | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: tensor.splat (f32) -> tensor<2x3xf32>; linalg.generic (tens |
| 092 | gt.Tensor | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xf32>, tensor<2x3xf32>, tensor<2x |
| 093 | hardtanh.default | HOST136 | f32 capture | wrong | 180 | out0[f32]: max_abs_err=0.00624999 |
| 094 | index.Tensor | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2xi64>, tensor<2x3xf32>) -> tensor<2 |
| 095 | index_put.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: scf.for (index, index, index, tensor<4x3xf32>) -> tensor<4x |
| 096 | index_select.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2xi64>, tensor<2x3xf32>) -> tensor<2 |
| 097 | isinf.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor |
| 098 | isnan.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xf32>, tensor<2x3xi1>) -> tensor< |
| 099 | le.Scalar | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: tensor.splat (f32) -> tensor<2x3xf32>; linalg.generic (tens |
| 100 | le.Tensor | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xf32>, tensor<2x3xf32>, tensor<2x |
| 101 | leaky_relu.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: tensor.splat (f32) -> tensor<2x3xf32>; linalg.generic (tens |
| 102 | log.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor |
| 103 | log10.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor |
| 104 | log1p.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor |
| 105 | log2.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor |
| 106 | logical_and.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xi1>, tensor<2x3xi1>, tensor<2x3x |
| 107 | logical_not.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xi1>, tensor<2x3xi1>) -> tensor<2 |
| 108 | logical_or.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xi1>, tensor<2x3xi1>, tensor<2x3x |
| 109 | logical_xor.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xi1>, tensor<2x3xi1>, tensor<2x3x |
| 110 | lt.Scalar | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: tensor.splat (f32) -> tensor<2x3xf32>; linalg.generic (tens |
| 111 | lt.Tensor | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xf32>, tensor<2x3xf32>, tensor<2x |
| 112 | masked_scatter.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: tensor.collapse_shape (tensor<2x3xf32>) -> tensor<6xf32>; t |
| 113 | max.dim | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: tensor.splat (f32) -> tensor<2xf32>; tensor.splat (i64) ->  |
| 114 | max_pool2d_with_indices.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: tensor.splat (f32) -> tensor<1x1x2x2xf32>; tensor.splat (i6 |
| 115 | max_pool2d_with_indices_backward.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: tensor.splat (f32) -> tensor<1x1x4x4xf32>; scf.for (index,  |
| 116 | max_pool3d_with_indices.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: tensor.splat (f32) -> tensor<1x1x2x2x2xf32>; tensor.splat ( |
| 117 | maximum.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "floating expression ('max', ('x', 0), ('x', 1)) of two live operands is neither affine nor  |
| 120 | min.dim | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: tensor.splat (f32) -> tensor<3xf32>; tensor.splat (i64) ->  |
| 121 | minimum.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "floating expression ('min', ('x', 0), ('x', 1)) of two live operands is neither affine nor  |
| 124 | mul.Tensor | HOST136 | f32 capture | wrong | 242 | out0[f32]: max_abs_err=0.00625001 |
| 125 | native_dropout.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: ml_program.global_load () -> tensor<625xi64>; scf.for (inde |
| 126 | native_group_norm.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: tensor.collapse_shape (tensor<2x4x2x2xf32>) -> tensor<32xf3 |
| 127 | native_group_norm_backward.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x4x2x2xf32>, tensor<2x4x2x2xf32>, t |
| 128 | native_layer_norm.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x1xf32>, tensor<2x1xf32>) -> tensor |
| 129 | native_layer_norm_backward.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: tensor.collapse_shape (tensor<2x1xf32>) -> tensor<2xf32>; t |
| 130 | ne.Scalar | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: tensor.splat (f32) -> tensor<2x3xf32>; linalg.generic (tens |
| 131 | ne.Tensor | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xf32>, tensor<2x3xf32>, tensor<2x |
| 133 | nonzero.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: tensor.collapse_shape (tensor<2x3xi1>) -> tensor<6xi1>; scf |
| 135 | pow.Scalar | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor |
| 136 | pow.Tensor_Scalar | HOST136 | f32 capture | wrong | 307 | out0[f32]: max_abs_err=1.07812 |
| 137 | pow.Tensor_Tensor | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xf32>, tensor<2x3xf32>, tensor<2x |
| 138 | prod.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: tensor.splat (f32) -> tensor<f32>; linalg.reduce (tensor<2x |
| 139 | prod.dim_int | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: tensor.splat (f32) -> tensor<2xf32>; linalg.reduce (tensor< |
| 140 | rand.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: ml_program.global_load () -> tensor<625xi64>; scf.for (inde |
| 141 | randn.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: ml_program.global_load () -> tensor<625xi64>; ml_program.gl |
| 142 | randperm.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: ml_program.global_load () -> tensor<625xi64>; scf.for (inde |
| 143 | reciprocal.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "division by a value which can be zero is outside the rational model", "op": "arith.divf"} |
| 148 | remainder.Scalar | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: tensor.splat (f32) -> tensor<2x3xf32>; linalg.generic (tens |
| 149 | remainder.Tensor | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xf32>, tensor<2x3xf32>, tensor<2x |
| 153 | resize_.default | HOST136 | f32 capture | wrong | 12 | N kernel outputs, N reference outputs |
| 154 | round.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor |
| 155 | rsqrt.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor |
| 157 | scatter.src | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xf32>) -> tensor<2x3xf32> maps=[a |
| 158 | scatter.value | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xf32>) -> tensor<2x3xf32> maps=[a |
| 159 | scatter_add.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xf32>) -> tensor<2x3xf32> maps=[a |
| 160 | scatter_reduce.two | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xf32>) -> tensor<2x3xf32> maps=[a |
| 163 | sigmoid.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor |
| 164 | sign.default | HOST136 | f32 capture | wrong | 179 | HOST-ONLY overload emitted accelerator opcodes (retired 179, static 179) |
| 165 | sin.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor |
| 166 | sinh.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor |
| 169 | sort.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xi64>) -> tensor<2x3xi64> maps=[a |
| 171 | sqrt.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor |
| 177 | sym_is_contiguous.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "FILL states integer codes, not the f32 value 1.0", "op": "arith.constant"} |
| 178 | sym_numel.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "FILL states integer codes, not the f32 value 6.0", "op": "arith.constant"} |
| 179 | sym_size.int | HOST136 | f32 capture | declined |  | declined-object: {"reason": "FILL states integer codes, not the f32 value 3.0", "op": "arith.constant"} |
| 180 | sym_storage_offset.default | HOST136 | f32 capture | wrong | 6 | HOST-ONLY overload emitted accelerator opcodes (retired 6, static 6) |
| 181 | sym_stride.int | HOST136 | f32 capture | declined |  | declined-object: {"reason": "FILL states integer codes, not the f32 value 3.0", "op": "arith.constant"} |
| 182 | tan.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor |
| 183 | tanh.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor |
| 184 | topk.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xi64>) -> tensor<2x3xi64> maps=[a |
| 185 | trunc.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor |
| 187 | upsample_bilinear2d.vec | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<1x1x5x5xf32>) -> tensor<1x1x5x5xf32> |
| 189 | var.correction | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: tensor.splat (f32) -> tensor<2xf32>; linalg.reduce (tensor< |
| 190 | var.dim | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: tensor.splat (f32) -> tensor<3xf32>; linalg.reduce (tensor< |
| 192 | where.self | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for linalg program: linalg.generic (tensor<2x3xi1>, tensor<2x3xf32>, tensor<2x3 |

## FULL definition ('supported' = numerical AND host-compute AND instruction-trace)

**DEVICE57: 57/57 weak pass (RoCC retired + exact output) -> 57/57 meets the full definition.**  HOST136: n/a (kept as zero accelerator opcodes + correct output: 7/136); host-compute and trace checks do not apply.

Checks (the grader's own functions, run unmodified in the FIN6yn neutral release namespace: operand-selection sidecar e5f2486b, observer active): host-compute = offload_census._source_host_compute -> host_compute_audit.audit_group, budget 1.0 host arithmetic ops/element (also 0.25 float/convert ops/element, 0.5 scalar-payload/element-byte), category host_compute_in_accelerator_group; instruction-trace = rocc.decode.decode_module(lowered LLVM) -> trace_check.check(trace, capsule.expected, cb, address_model=pointer_args, subsumes, target, lowered_module) with the op-capsule registry's own `expected` modes (the grader's trace is the static decode of the emitted .insn stream, not the Spike log). Numerical = this harness's exact (device57) comparison on Spike.

| step | n |
|---|---|
| DEVICE57 total | 57 |
| weak pass (RoCC insns retired + exact output) | 57 |
|   of which host_compute pass | 57 |
|   of which host_compute FAIL (incl. census silent) | 0 |
|   of which host_compute unknown | 0 |
|   of which trace pass | 57 |
|   of which trace unavailable_fields/protocol | 0 |
|   of which trace fail | 0 |
| meets full definition (strict: host_compute must be 'pass') | 57 |
| meets full definition if declared_host (not judged, veto does not fire) is accepted | 57 |

### DEVICE57 per overload (full definition)

| # | overload | numerical | host_compute | host ops/elem (budget 1.0) | float ops/elem | trace | trace reason | meets full definition |
|---|---|---|---|---|---|---|---|---|
| 000 | _adaptive_avg_pool2d.default | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 001 | _adaptive_avg_pool2d_backward.default | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 002 | _adaptive_avg_pool3d.default | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 014 | _to_copy.default | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 018 | adaptive_avg_pool1d.default | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 019 | add.Scalar | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 020 | add.Tensor | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 021 | addmm.default | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 022 | alias.default | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 031 | as_strided.default | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 038 | avg_pool1d.default | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 039 | avg_pool2d.default | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 040 | avg_pool2d_backward.default | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 041 | avg_pool3d.default | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 049 | bmm.default | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 050 | cat.default | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 054 | clone.default | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 055 | col2im.default | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 056 | constant_pad_nd.default | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 057 | convolution.default | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 058 | convolution_backward.default | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 059 | copy.default | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 062 | cumsum.default | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 063 | diagonal.default | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 064 | div.Scalar | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 077 | expand.default | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 079 | fill.Scalar | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 080 | flip.default | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 084 | full.default | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 085 | full_like.default | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 118 | mean.default | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 119 | mean.dim | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 122 | mm.default | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 123 | mul.Scalar | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 132 | neg.default | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 134 | permute.default | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 144 | reflection_pad1d.default | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 145 | reflection_pad2d.default | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 146 | reflection_pad3d.default | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 147 | relu.default | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 150 | repeat.default | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 151 | replication_pad2d.default | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 152 | replication_pad3d.default | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 156 | scalar_tensor.default | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 161 | select.int | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 162 | select_scatter.default | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 167 | slice.Tensor | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 168 | slice_scatter.default | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 170 | split_with_sizes.default | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 172 | squeeze.dim | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 173 | squeeze.dims | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 174 | sub.Scalar | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 175 | sub.Tensor | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 176 | sum.dim_IntList | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 186 | unsqueeze.default | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 188 | upsample_nearest2d.vec | pass | pass | 0.0 | 0.0 | pass |  | YES |
| 191 | view.default | pass | pass | 0.0 | 0.0 | pass |  | YES |

## Harness controls

* ctl-movement (correct i8 movement program, correct reference): expect outcome ok with device insns > 0: got ok / 6.
* ctl-movement-neg (same, one reference element corrupted): expect wrong: got wrong.
