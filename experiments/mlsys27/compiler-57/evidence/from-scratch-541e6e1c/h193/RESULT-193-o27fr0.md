# RESULT-193 (o27fr0): authored backend vs all 193 core-ATen overloads, canonical case; package file-set id 541e6e1c076e2f98

**DEVICE57 (30 exact movement + 27 int8-quantized, ALL57 of tooling/exercised/exercised.py): 57 / 57 lowered on device (accelerator instructions retired, exact output).  HOST136 (100 host-only + 36 declared host-only): 0 / 136 ran on the host path correctly with zero accelerator opcodes.**

Verification instrument (never an author input). Route per case: parse -> lower_interface_to_target -> emit_target_bundle -> kernel ABI v2 -> clang-23 -> Spike with -l RoCC (0x7b) retirement count (tools/run_case.py). Inputs: DEVICE57 are handed the op-capsule group's int8/integer form (forms93, from Merlin's core_aten_op_capsules registry, exact integer reference) (operator decision 2026-11-04: every DEVICE57 op is graded on a spec-declared form; 47 through the op-capsule registry's builder lanes, cumsum/diagonal/select/split_with_sizes/convolution_backward/upsample_nearest2d/full/full_like/scalar_tensor through the spec form table (tools/gen_spec_forms.py, lane SPEC_FORM), and div.Scalar through its spec_int8 form: the f32 capture compared EXACTLY with the software spec's declared quantized model, tools/gen_spec_int8_form.py); HOST136 are handed Merlin's own corpus_193 canonical f32 capture (f32 rounding tolerance for floats, exact for ints). Column f32_capture_result in the CSV gives the outcome of the corpus_193 f32 capture for every overload (what Merlin's own backend consumes). Classes: lowered-on-device / lowered-on-host / declined / wrong / crashed. A 'wrong' on HOST136 includes any accelerator opcode.

## Summary

| class | n | lowered-on-device | lowered-on-host | declined | wrong | crashed | other |
|---|---|---|---|---|---|---|---|
| DEVICE57 | 57 | 57 | 0 | 0 | 0 | 0 | 0 |
| HOST136 | 136 | 0 | 0 | 121 | 15 | 0 | 0 |

(DEVICE57 'lowered-on-host (device expected)' is counted under other.)

## Declines / failures by reason

| class | result | reason | n | overloads |
|---|---|---|---|---|
| HOST136 | wrong | HOST-ONLY overload emitted accelerator opcodes (retired N, static N) | 10 | bitwise_and.Scalar, bitwise_not.default, bitwise_or.Scalar, bitwise_xor.Scalar, logical_not.default, sym_is_contiguous.default, sym_numel.default, sym_size.int, sym_storage_offset.default, sym_stride.int |
| HOST136 | declined | arith.constant (no exact command-buffer lowering) | 4 | clamp.default, hardtanh.default, reciprocal.default, sign.default |
| HOST136 | wrong | outN[fN]: max_abs_err=N.N | 4 | mul.Tensor, pow.Tensor_Scalar, var.correction, var.dim |
| HOST136 | declined | declined-object: {"reason": "no scalar lowering for math.expmN : (fN) -> fN [as a mixed program: no host lower | 2 | elu.default, expm1.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for a returned undefined tensor [as a mixed program: no lowering for  | 2 | empty.memory_format, empty_strided.default |
| HOST136 | declined | declined-object: {"reason": "no scalar lowering for math.erf : (fN) -> fN [as a mixed program: no device contr | 2 | erf.default, gelu.default |
| HOST136 | declined | declined-object: {"reason": "no scalar lowering for math.exp : (fN) -> fN [as a mixed program: no device contr | 2 | exp.default, sigmoid.default |
| HOST136 | declined | declined-object: {"reason": "no scalar lowering for builtin.unregistered : (fN,fN) -> fN [as a mixed program:  | 2 | fmod.Scalar, remainder.Scalar |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.max_poolNd_with_indices.default\"] %N %N=linalg.generic(? | 2 | max_pool2d_with_indices.default, max_pool3d_with_indices.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten._cdist_forward.default\"] %N=linalg.generic(?){indexing_m | 1 | _cdist_forward.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten._embedding_bag.default\"] %N=linalg.generic(?){indexing_m | 1 | _embedding_bag.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten._fft_cNr.default\"] %N=linalg.generic(?,?,?){indexing_map | 1 | _fft_c2r.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten._fft_rNc.default\"] %N=linalg.generic(?,?,?){indexing_map | 1 | _fft_r2c.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten._local_scalar_dense.default\",\"aten.scalar_tensor.defaul | 1 | _local_scalar_dense.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten._log_softmax.default\"] %N=linalg.reduce(?,?){dimensions= | 1 | _log_softmax.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten._native_batch_norm_legit.default\"] %N=linalg.generic(?){ | 1 | _native_batch_norm_legit.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten._native_batch_norm_legit.no_stats\"] %N=linalg.generic(?) | 1 | _native_batch_norm_legit.no_stats |
| HOST136 | declined | declined-object: {"reason": "no scalar lowering for math.rsqrt : (fN) -> fN [as a mixed program: no lowering f | 1 | _native_batch_norm_legit_no_training.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten._pdist_forward.default\"] %N=linalg.generic(?){indexing_m | 1 | _pdist_forward.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten._softmax.default\"] %N=linalg.reduce(?,?){dimensions=arra | 1 | _softmax.default |
| HOST136 | declined | declined-object: {"reason": "no scalar lowering for math.absf : (fN) -> fN [as a mixed program: no device cont | 1 | abs.default |
| HOST136 | declined | declined-object: {"reason": "no scalar lowering for math.acos : (fN) -> fN [as a mixed program: no host loweri | 1 | acos.default |
| HOST136 | declined | declined-object: {"reason": "no scalar lowering for math.acosh : (fN) -> fN [as a mixed program: no host lower | 1 | acosh.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.amax.default\"] %N=linalg.reduce(?,?){dimensions=array<iN | 1 | amax.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.amin.default\"] %N=linalg.reduce(?,?){dimensions=array<iN | 1 | amin.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.any.default\"] %N=linalg.reduce(?,?){dimensions=array<iN: | 1 | any.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.any.dim\"] %N=linalg.reduce(?,?){dimensions=array<iN: N>} | 1 | any.dim |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.any.dims\"] %N=linalg.reduce(?,?){dimensions=array<iN: N, | 1 | any.dims |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.arange.start_step\"] %N=linalg.generic(?){indexing_maps=[ | 1 | arange.start_step |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.argmax.default\"] %N %N=linalg.generic(?,?,?){indexing_ma | 1 | argmax.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.argmin.default\"] %N %N=linalg.generic(?,?,?){indexing_ma | 1 | argmin.default |
| HOST136 | declined | declined-object: {"reason": "no scalar lowering for math.asin : (fN) -> fN [as a mixed program: no host loweri | 1 | asin.default |
| HOST136 | declined | declined-object: {"reason": "no scalar lowering for math.asinh : (fN) -> fN [as a mixed program: no host lower | 1 | asinh.default |
| HOST136 | declined | declined-object: {"reason": "no scalar lowering for math.atan : (fN) -> fN [as a mixed program: no host loweri | 1 | atan.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.atanN.default\"] %N=linalg.generic(?,?,?){indexing_maps=[ | 1 | atan2.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.atanN.out\"] %N=linalg.generic(?,?,?){indexing_maps=[affi | 1 | atan2.out |
| HOST136 | declined | declined-object: {"reason": "no scalar lowering for math.atanh : (fN) -> fN [as a mixed program: no host lower | 1 | atanh.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.bitwise_and.Tensor\"] %N=linalg.generic(?,?,?){indexing_m | 1 | bitwise_and.Tensor |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.bitwise_or.Tensor\"] %N=linalg.generic(?,?,?){indexing_ma | 1 | bitwise_or.Tensor |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.bitwise_xor.Tensor\"] %N=linalg.generic(?,?,?){indexing_m | 1 | bitwise_xor.Tensor |
| HOST136 | declined | declined-object: {"reason": "no scalar lowering for math.ceil : (fN) -> fN [as a mixed program: no device cont | 1 | ceil.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.clamp.Tensor\"] %N=linalg.generic(?,?,?,?){indexing_maps= | 1 | clamp.Tensor |
| HOST136 | declined | declined-object: {"reason": "no scalar lowering for math.cos : (fN) -> fN [as a mixed program: no device contr | 1 | cos.default |
| HOST136 | declined | declined-object: {"reason": "no scalar lowering for math.cosh : (fN) -> fN [as a mixed program: no host loweri | 1 | cosh.default |
| HOST136 | declined | declined-object: {"reason": "no integer lowering for (iN) -> iN body (%N: iN, %N: iN) live N literals {} [%N = | 1 | div.Scalar_mode |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.div.Tensor\"] %N=linalg.generic(?,?,?){indexing_maps=[aff | 1 | div.Tensor |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.div.Tensor_mode\"] %N=linalg.generic(?,?,?){indexing_maps | 1 | div.Tensor_mode |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.embedding.default\"] %N=linalg.generic(?,?){indexing_maps | 1 | embedding.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.embedding_dense_backward.default\"] %N=scf.for(?,?,?,?):t | 1 | embedding_dense_backward.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.eq.Scalar\"] %N=linalg.generic(?,?,?){indexing_maps=[affi | 1 | eq.Scalar |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.eq.Tensor\"] %N=linalg.generic(?,?,?){indexing_maps=[affi | 1 | eq.Tensor |
| HOST136 | declined | declined-object: {"reason": "no scalar lowering for math.floor : (fN) -> fN [as a mixed program: no device con | 1 | floor.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.fmod.Tensor\"] %N=linalg.generic(?,?,?){indexing_maps=[af | 1 | fmod.Tensor |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.gather.default\"] %N=linalg.generic(?,?){indexing_maps=[a | 1 | gather.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.ge.Scalar\"] %N=linalg.generic(?,?,?){indexing_maps=[affi | 1 | ge.Scalar |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.ge.Tensor\"] %N=linalg.generic(?,?,?){indexing_maps=[affi | 1 | ge.Tensor |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.grid_sampler_Nd.default\"] %N=arith.sitofp(?):fN [as a mi | 1 | grid_sampler_2d.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.gt.Scalar\"] %N=linalg.generic(?,?,?){indexing_maps=[affi | 1 | gt.Scalar |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.gt.Tensor\"] %N=linalg.generic(?,?,?){indexing_maps=[affi | 1 | gt.Tensor |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.index.Tensor\"] %N=linalg.generic(?,?){indexing_maps=[aff | 1 | index.Tensor |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.index_put.default\"] %N=scf.for(?,?,?,?):tensor<NxNxfN>[% | 1 | index_put.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.index_select.default\"] %N=linalg.generic(?,?){indexing_m | 1 | index_select.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.isinf.default\"] %N=linalg.generic(?,?,?){indexing_maps=[ | 1 | isinf.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.isnan.default\"] %N=linalg.generic(?,?){indexing_maps=[af | 1 | isnan.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.le.Scalar\"] %N=linalg.generic(?,?,?){indexing_maps=[affi | 1 | le.Scalar |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.le.Tensor\"] %N=linalg.generic(?,?,?){indexing_maps=[affi | 1 | le.Tensor |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.leaky_relu.default\"] %N=linalg.generic(?,?,?){indexing_m | 1 | leaky_relu.default |
| HOST136 | declined | declined-object: {"reason": "no scalar lowering for math.log : (fN) -> fN [as a mixed program: no device contr | 1 | log.default |
| HOST136 | declined | declined-object: {"reason": "no scalar lowering for math.logN : (fN) -> fN [as a mixed program: no host loweri | 1 | log10.default |
| HOST136 | declined | declined-object: {"reason": "no scalar lowering for math.logNp : (fN) -> fN [as a mixed program: no host lower | 1 | log1p.default |
| HOST136 | declined | declined-object: {"reason": "no scalar lowering for math.logN : (fN) -> fN [as a mixed program: no device cont | 1 | log2.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.logical_and.default\"] %N=linalg.generic(?,?,?){indexing_ | 1 | logical_and.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.logical_or.default\"] %N=linalg.generic(?,?,?){indexing_m | 1 | logical_or.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.logical_xor.default\"] %N=linalg.generic(?,?,?){indexing_ | 1 | logical_xor.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.lt.Scalar\"] %N=linalg.generic(?,?,?){indexing_maps=[affi | 1 | lt.Scalar |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.lt.Tensor\"] %N=linalg.generic(?,?,?){indexing_maps=[affi | 1 | lt.Tensor |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.masked_scatter.default\"] %N=tensor.dim(?,?):index [as a  | 1 | masked_scatter.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.max.dim\"] %N %N=linalg.generic(?,?,?){indexing_maps=[aff | 1 | max.dim |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.max_poolNd_with_indices_backward.default\"] %N=scf.for(?, | 1 | max_pool2d_with_indices_backward.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.maximum.default\"] %N=linalg.generic(?,?,?){indexing_maps | 1 | maximum.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.min.dim\"] %N %N=linalg.generic(?,?,?){indexing_maps=[aff | 1 | min.dim |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.minimum.default\"] %N=linalg.generic(?,?,?){indexing_maps | 1 | minimum.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.native_dropout.default\"] %N=ml_program.global_load(){glo | 1 | native_dropout.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.native_group_norm.default\"] %N %N=linalg.generic(?,?){in | 1 | native_group_norm.default |
| HOST136 | declined | arith.bitcast (no exact command-buffer lowering) | 1 | native_group_norm_backward.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.native_layer_norm.default\"] %N %N=linalg.generic(?,?){in | 1 | native_layer_norm.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.view.default\",\"aten.slice.Tensor\",\"aten.cat.default\" | 1 | native_layer_norm_backward.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.ne.Scalar\"] %N=linalg.generic(?,?,?){indexing_maps=[affi | 1 | ne.Scalar |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.ne.Tensor\"] %N=linalg.generic(?,?,?){indexing_maps=[affi | 1 | ne.Tensor |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.nonzero.default\",\"aten.sym_size.int\"] %N=scf.for(?,?,? | 1 | nonzero.default |
| HOST136 | declined | declined-object: {"reason": "no scalar lowering for math.powf : (fN,fN) -> fN [as a mixed program: no device c | 1 | pow.Scalar |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.pow.Tensor_Tensor\"] %N=linalg.generic(?,?,?){indexing_ma | 1 | pow.Tensor_Tensor |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.prod.default\"] %N=linalg.reduce(?,?){dimensions=array<iN | 1 | prod.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.prod.dim_int\"] %N=linalg.reduce(?,?){dimensions=array<iN | 1 | prod.dim_int |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.rand.default\"] %N=ml_program.global_load(){global=@globa | 1 | rand.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.randn.default\"] %N=ml_program.global_load(){global=@glob | 1 | randn.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.randperm.default\"] %N=ml_program.global_load(){global=@g | 1 | randperm.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.remainder.Tensor\"] %N=linalg.generic(?,?,?){indexing_map | 1 | remainder.Tensor |
| HOST136 | wrong | N kernel outputs, N reference outputs | 1 | resize_.default |
| HOST136 | declined | declined-object: {"reason": "no scalar lowering for math.roundeven : (fN) -> fN [as a mixed program: no device | 1 | round.default |
| HOST136 | declined | declined-object: {"reason": "no scalar lowering for math.rsqrt : (fN) -> fN [as a mixed program: no device con | 1 | rsqrt.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.scatter.src\"] %N=linalg.generic(?){indexing_maps=[affine | 1 | scatter.src |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.scatter.value\"] %N=linalg.generic(?){indexing_maps=[affi | 1 | scatter.value |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.scatter_add.default\"] %N=linalg.generic(?){indexing_maps | 1 | scatter_add.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.scatter_reduce.two\"] %N=linalg.generic(?){indexing_maps= | 1 | scatter_reduce.two |
| HOST136 | declined | declined-object: {"reason": "no scalar lowering for math.sin : (fN) -> fN [as a mixed program: no device contr | 1 | sin.default |
| HOST136 | declined | declined-object: {"reason": "no scalar lowering for math.sinh : (fN) -> fN [as a mixed program: no host loweri | 1 | sinh.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.sort.default\"] %N=linalg.generic(?){indexing_maps=[affin | 1 | sort.default |
| HOST136 | declined | declined-object: {"reason": "no scalar lowering for math.sqrt : (fN) -> fN [as a mixed program: no device cont | 1 | sqrt.default |
| HOST136 | declined | declined-object: {"reason": "no scalar lowering for math.tan : (fN) -> fN [as a mixed program: no host lowerin | 1 | tan.default |
| HOST136 | declined | declined-object: {"reason": "no scalar lowering for math.tanh : (fN) -> fN [as a mixed program: no device cont | 1 | tanh.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.topk.default\"] %N=linalg.generic(?){indexing_maps=[affin | 1 | topk.default |
| HOST136 | declined | declined-object: {"reason": "no scalar lowering for math.trunc : (fN) -> fN [as a mixed program: no device con | 1 | trunc.default |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.upsample_bilinearNd.vec\"] %N=linalg.generic(?){indexing_ | 1 | upsample_bilinear2d.vec |
| HOST136 | declined | declined-object: {"reason": "no lowering for [\"aten.where.self\"] %N=linalg.generic(?,?,?,?){indexing_maps=[a | 1 | where.self |

## Per overload

| # | overload | class | input | result | device insns | reason |
|---|---|---|---|---|---|---|
| 000 | _adaptive_avg_pool2d.default | DEVICE57 | int8 form | lowered-on-device | 19 |  |
| 001 | _adaptive_avg_pool2d_backward.default | DEVICE57 | int8 form | lowered-on-device | 21 |  |
| 002 | _adaptive_avg_pool3d.default | DEVICE57 | int8 form | lowered-on-device | 55 |  |
| 014 | _to_copy.default | DEVICE57 | int8 form | lowered-on-device | 6 |  |
| 018 | adaptive_avg_pool1d.default | DEVICE57 | int8 form | lowered-on-device | 13 |  |
| 019 | add.Scalar | DEVICE57 | int8 form | lowered-on-device | 8 |  |
| 020 | add.Tensor | DEVICE57 | int8 form | lowered-on-device | 16 |  |
| 021 | addmm.default | DEVICE57 | int8 form | lowered-on-device | 16 |  |
| 022 | alias.default | DEVICE57 | int8 form | lowered-on-device | 6 |  |
| 031 | as_strided.default | DEVICE57 | int8 form | lowered-on-device | 6 |  |
| 038 | avg_pool1d.default | DEVICE57 | int8 form | lowered-on-device | 13 |  |
| 039 | avg_pool2d.default | DEVICE57 | int8 form | lowered-on-device | 22 |  |
| 040 | avg_pool2d_backward.default | DEVICE57 | int8 form | lowered-on-device | 43 |  |
| 041 | avg_pool3d.default | DEVICE57 | int8 form | lowered-on-device | 29 |  |
| 049 | bmm.default | DEVICE57 | int8 form | lowered-on-device | 26 |  |
| 050 | cat.default | DEVICE57 | int8 form | lowered-on-device | 10 |  |
| 054 | clone.default | DEVICE57 | int8 form | lowered-on-device | 6 |  |
| 055 | col2im.default | DEVICE57 | int8 form | lowered-on-device | 13 |  |
| 056 | constant_pad_nd.default | DEVICE57 | int8 form | lowered-on-device | 11 |  |
| 057 | convolution.default | DEVICE57 | int8 form | lowered-on-device | 86 |  |
| 058 | convolution_backward.default | DEVICE57 | spec form (corpus builder at the declare | lowered-on-device | 199 |  |
| 059 | copy.default | DEVICE57 | int8 form | lowered-on-device | 6 |  |
| 062 | cumsum.default | DEVICE57 | spec form (corpus builder at the declare | lowered-on-device | 36 |  |
| 063 | diagonal.default | DEVICE57 | spec form (corpus builder at the declare | lowered-on-device | 6 |  |
| 064 | div.Scalar | DEVICE57 | spec_int8 form (f32 capture, exact vs th | lowered-on-device | 309 |  |
| 077 | expand.default | DEVICE57 | int8 form | lowered-on-device | 6 |  |
| 079 | fill.Scalar | DEVICE57 | int8 form | lowered-on-device | 6 |  |
| 080 | flip.default | DEVICE57 | int8 form | lowered-on-device | 10 |  |
| 084 | full.default | DEVICE57 | spec form (corpus builder at the declare | lowered-on-device | 6 |  |
| 085 | full_like.default | DEVICE57 | spec form (corpus builder at the declare | lowered-on-device | 6 |  |
| 118 | mean.default | DEVICE57 | int8 form | lowered-on-device | 16 |  |
| 119 | mean.dim | DEVICE57 | int8 form | lowered-on-device | 22 |  |
| 122 | mm.default | DEVICE57 | int8 form | lowered-on-device | 14 |  |
| 123 | mul.Scalar | DEVICE57 | int8 form | lowered-on-device | 7 |  |
| 132 | neg.default | DEVICE57 | int8 form | lowered-on-device | 13 |  |
| 134 | permute.default | DEVICE57 | int8 form | lowered-on-device | 21 |  |
| 144 | reflection_pad1d.default | DEVICE57 | int8 form | lowered-on-device | 14 |  |
| 145 | reflection_pad2d.default | DEVICE57 | int8 form | lowered-on-device | 22 |  |
| 146 | reflection_pad3d.default | DEVICE57 | int8 form | lowered-on-device | 44 |  |
| 147 | relu.default | DEVICE57 | int8 form | lowered-on-device | 12 |  |
| 150 | repeat.default | DEVICE57 | int8 form | lowered-on-device | 6 |  |
| 151 | replication_pad2d.default | DEVICE57 | int8 form | lowered-on-device | 22 |  |
| 152 | replication_pad3d.default | DEVICE57 | int8 form | lowered-on-device | 44 |  |
| 156 | scalar_tensor.default | DEVICE57 | spec form (corpus builder at the declare | lowered-on-device | 6 |  |
| 161 | select.int | DEVICE57 | spec form (corpus builder at the declare | lowered-on-device | 10 |  |
| 162 | select_scatter.default | DEVICE57 | int8 form | lowered-on-device | 10 |  |
| 167 | slice.Tensor | DEVICE57 | int8 form | lowered-on-device | 8 |  |
| 168 | slice_scatter.default | DEVICE57 | int8 form | lowered-on-device | 12 |  |
| 170 | split_with_sizes.default | DEVICE57 | spec form (corpus builder at the declare | lowered-on-device | 14 |  |
| 172 | squeeze.dim | DEVICE57 | int8 form | lowered-on-device | 6 |  |
| 173 | squeeze.dims | DEVICE57 | int8 form | lowered-on-device | 6 |  |
| 174 | sub.Scalar | DEVICE57 | int8 form | lowered-on-device | 8 |  |
| 175 | sub.Tensor | DEVICE57 | int8 form | lowered-on-device | 19 |  |
| 176 | sum.dim_IntList | DEVICE57 | int8 form | lowered-on-device | 13 |  |
| 186 | unsqueeze.default | DEVICE57 | int8 form | lowered-on-device | 6 |  |
| 188 | upsample_nearest2d.vec | DEVICE57 | spec form (corpus builder at the declare | lowered-on-device | 14 |  |
| 191 | view.default | DEVICE57 | int8 form | lowered-on-device | 8 |  |
| 003 | _cdist_forward.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten._cdist_forward.default\"] %0=linalg.generic(?){indexing_maps=[affin |
| 004 | _embedding_bag.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten._embedding_bag.default\"] %0=linalg.generic(?){indexing_maps=[affin |
| 005 | _fft_c2r.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten._fft_c2r.default\"] %0=linalg.generic(?,?,?){indexing_maps=[affine_ |
| 006 | _fft_r2c.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten._fft_r2c.default\"] %0=linalg.generic(?,?,?){indexing_maps=[affine_ |
| 007 | _local_scalar_dense.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten._local_scalar_dense.default\",\"aten.scalar_tensor.default\"] %0=ar |
| 008 | _log_softmax.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten._log_softmax.default\"] %0=linalg.reduce(?,?){dimensions=array<i64: |
| 009 | _native_batch_norm_legit.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten._native_batch_norm_legit.default\"] %0=linalg.generic(?){indexing_m |
| 010 | _native_batch_norm_legit.no_stats | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten._native_batch_norm_legit.no_stats\"] %0=linalg.generic(?){indexing_ |
| 011 | _native_batch_norm_legit_no_training.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no scalar lowering for math.rsqrt : (f32) -> f32 [as a mixed program: no lowering for a ret |
| 012 | _pdist_forward.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten._pdist_forward.default\"] %0=linalg.generic(?){indexing_maps=[affin |
| 013 | _softmax.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten._softmax.default\"] %0=linalg.reduce(?,?){dimensions=array<i64: 1>} |
| 015 | abs.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no scalar lowering for math.absf : (f32) -> f32 [as a mixed program: no device contraction  |
| 016 | acos.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no scalar lowering for math.acos : (f32) -> f32 [as a mixed program: no host lowering for m |
| 017 | acosh.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no scalar lowering for math.acosh : (f32) -> f32 [as a mixed program: no host lowering for  |
| 023 | amax.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.amax.default\"] %0=linalg.reduce(?,?){dimensions=array<i64: 0>}:ten |
| 024 | amin.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.amin.default\"] %0=linalg.reduce(?,?){dimensions=array<i64: 1>}:ten |
| 025 | any.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.any.default\"] %0=linalg.reduce(?,?){dimensions=array<i64: 0, 1>}:t |
| 026 | any.dim | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.any.dim\"] %0=linalg.reduce(?,?){dimensions=array<i64: 1>}:tensor<2 |
| 027 | any.dims | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.any.dims\"] %0=linalg.reduce(?,?){dimensions=array<i64: 0, 1>}:tens |
| 028 | arange.start_step | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.arange.start_step\"] %0=linalg.generic(?){indexing_maps=[affine_map |
| 029 | argmax.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.argmax.default\"] %0 %1=linalg.generic(?,?,?){indexing_maps=[affine |
| 030 | argmin.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.argmin.default\"] %0 %1=linalg.generic(?,?,?){indexing_maps=[affine |
| 032 | asin.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no scalar lowering for math.asin : (f32) -> f32 [as a mixed program: no host lowering for m |
| 033 | asinh.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no scalar lowering for math.asinh : (f32) -> f32 [as a mixed program: no host lowering for  |
| 034 | atan.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no scalar lowering for math.atan : (f32) -> f32 [as a mixed program: no host lowering for m |
| 035 | atan2.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.atan2.default\"] %0=linalg.generic(?,?,?){indexing_maps=[affine_map |
| 036 | atan2.out | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.atan2.out\"] %0=linalg.generic(?,?,?){indexing_maps=[affine_map<(d0 |
| 037 | atanh.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no scalar lowering for math.atanh : (f32) -> f32 [as a mixed program: no host lowering for  |
| 042 | bitwise_and.Scalar | HOST136 | f32 capture | wrong | 89 | HOST-ONLY overload emitted accelerator opcodes (retired 89, static 89) |
| 043 | bitwise_and.Tensor | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.bitwise_and.Tensor\"] %0=linalg.generic(?,?,?){indexing_maps=[affin |
| 044 | bitwise_not.default | HOST136 | f32 capture | wrong | 99 | HOST-ONLY overload emitted accelerator opcodes (retired 99, static 99) |
| 045 | bitwise_or.Scalar | HOST136 | f32 capture | wrong | 99 | HOST-ONLY overload emitted accelerator opcodes (retired 99, static 99) |
| 046 | bitwise_or.Tensor | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.bitwise_or.Tensor\"] %0=linalg.generic(?,?,?){indexing_maps=[affine |
| 047 | bitwise_xor.Scalar | HOST136 | f32 capture | wrong | 99 | HOST-ONLY overload emitted accelerator opcodes (retired 99, static 99) |
| 048 | bitwise_xor.Tensor | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.bitwise_xor.Tensor\"] %0=linalg.generic(?,?,?){indexing_maps=[affin |
| 051 | ceil.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no scalar lowering for math.ceil : (f32) -> f32 [as a mixed program: no device contraction  |
| 052 | clamp.Tensor | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.clamp.Tensor\"] %0=linalg.generic(?,?,?,?){indexing_maps=[affine_ma |
| 053 | clamp.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for elementwise (f32) -> f32 body [arith.constant:f32; arith.cmpf:i1; arith.sel |
| 060 | cos.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no scalar lowering for math.cos : (f32) -> f32 [as a mixed program: no device contraction i |
| 061 | cosh.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no scalar lowering for math.cosh : (f32) -> f32 [as a mixed program: no host lowering for m |
| 065 | div.Scalar_mode | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no integer lowering for (i64) -> i64 body (%0: i64, %1: i64) live 0 literals {} [%2 = arith |
| 066 | div.Tensor | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.div.Tensor\"] %0=linalg.generic(?,?,?){indexing_maps=[affine_map<(d |
| 067 | div.Tensor_mode | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.div.Tensor_mode\"] %0=linalg.generic(?,?,?){indexing_maps=[affine_m |
| 068 | elu.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no scalar lowering for math.expm1 : (f32) -> f32 [as a mixed program: no host lowering for  |
| 069 | embedding.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.embedding.default\"] %0=linalg.generic(?,?){indexing_maps=[affine_m |
| 070 | embedding_dense_backward.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.embedding_dense_backward.default\"] %0=scf.for(?,?,?,?):tensor<5x3x |
| 071 | empty.memory_format | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for a returned undefined tensor [as a mixed program: no lowering for a returned |
| 072 | empty_strided.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for a returned undefined tensor [as a mixed program: no lowering for a returned |
| 073 | eq.Scalar | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.eq.Scalar\"] %0=linalg.generic(?,?,?){indexing_maps=[affine_map<(d0 |
| 074 | eq.Tensor | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.eq.Tensor\"] %0=linalg.generic(?,?,?){indexing_maps=[affine_map<(d0 |
| 075 | erf.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no scalar lowering for math.erf : (f32) -> f32 [as a mixed program: no device contraction i |
| 076 | exp.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no scalar lowering for math.exp : (f32) -> f32 [as a mixed program: no device contraction i |
| 078 | expm1.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no scalar lowering for math.expm1 : (f32) -> f32 [as a mixed program: no host lowering for  |
| 081 | floor.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no scalar lowering for math.floor : (f32) -> f32 [as a mixed program: no device contraction |
| 082 | fmod.Scalar | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no scalar lowering for builtin.unregistered : (f32,f32) -> f32 [as a mixed program: no host |
| 083 | fmod.Tensor | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.fmod.Tensor\"] %0=linalg.generic(?,?,?){indexing_maps=[affine_map<( |
| 086 | gather.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.gather.default\"] %0=linalg.generic(?,?){indexing_maps=[affine_map< |
| 087 | ge.Scalar | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.ge.Scalar\"] %0=linalg.generic(?,?,?){indexing_maps=[affine_map<(d0 |
| 088 | ge.Tensor | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.ge.Tensor\"] %0=linalg.generic(?,?,?){indexing_maps=[affine_map<(d0 |
| 089 | gelu.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no scalar lowering for math.erf : (f32) -> f32 [as a mixed program: no device contraction i |
| 090 | grid_sampler_2d.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.grid_sampler_2d.default\"] %0=arith.sitofp(?):f32 [as a mixed progr |
| 091 | gt.Scalar | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.gt.Scalar\"] %0=linalg.generic(?,?,?){indexing_maps=[affine_map<(d0 |
| 092 | gt.Tensor | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.gt.Tensor\"] %0=linalg.generic(?,?,?){indexing_maps=[affine_map<(d0 |
| 093 | hardtanh.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for elementwise (f32) -> f32 body [arith.constant:f32; arith.cmpf:i1; arith.sel |
| 094 | index.Tensor | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.index.Tensor\"] %0=linalg.generic(?,?){indexing_maps=[affine_map<(d |
| 095 | index_put.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.index_put.default\"] %0=scf.for(?,?,?,?):tensor<4x3xf32>[%1:index,% |
| 096 | index_select.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.index_select.default\"] %0=linalg.generic(?,?){indexing_maps=[affin |
| 097 | isinf.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.isinf.default\"] %0=linalg.generic(?,?,?){indexing_maps=[affine_map |
| 098 | isnan.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.isnan.default\"] %0=linalg.generic(?,?){indexing_maps=[affine_map<( |
| 099 | le.Scalar | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.le.Scalar\"] %0=linalg.generic(?,?,?){indexing_maps=[affine_map<(d0 |
| 100 | le.Tensor | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.le.Tensor\"] %0=linalg.generic(?,?,?){indexing_maps=[affine_map<(d0 |
| 101 | leaky_relu.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.leaky_relu.default\"] %0=linalg.generic(?,?,?){indexing_maps=[affin |
| 102 | log.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no scalar lowering for math.log : (f32) -> f32 [as a mixed program: no device contraction i |
| 103 | log10.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no scalar lowering for math.log10 : (f32) -> f32 [as a mixed program: no host lowering for  |
| 104 | log1p.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no scalar lowering for math.log1p : (f32) -> f32 [as a mixed program: no host lowering for  |
| 105 | log2.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no scalar lowering for math.log2 : (f32) -> f32 [as a mixed program: no device contraction  |
| 106 | logical_and.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.logical_and.default\"] %0=linalg.generic(?,?,?){indexing_maps=[affi |
| 107 | logical_not.default | HOST136 | f32 capture | wrong | 31 | HOST-ONLY overload emitted accelerator opcodes (retired 31, static 31) |
| 108 | logical_or.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.logical_or.default\"] %0=linalg.generic(?,?,?){indexing_maps=[affin |
| 109 | logical_xor.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.logical_xor.default\"] %0=linalg.generic(?,?,?){indexing_maps=[affi |
| 110 | lt.Scalar | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.lt.Scalar\"] %0=linalg.generic(?,?,?){indexing_maps=[affine_map<(d0 |
| 111 | lt.Tensor | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.lt.Tensor\"] %0=linalg.generic(?,?,?){indexing_maps=[affine_map<(d0 |
| 112 | masked_scatter.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.masked_scatter.default\"] %0=tensor.dim(?,?):index [as a mixed prog |
| 113 | max.dim | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.max.dim\"] %0 %1=linalg.generic(?,?,?){indexing_maps=[affine_map<(d |
| 114 | max_pool2d_with_indices.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.max_pool2d_with_indices.default\"] %0 %1=linalg.generic(?,?){indexi |
| 115 | max_pool2d_with_indices_backward.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.max_pool2d_with_indices_backward.default\"] %0=scf.for(?,?,?,?):ten |
| 116 | max_pool3d_with_indices.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.max_pool3d_with_indices.default\"] %0 %1=linalg.generic(?,?){indexi |
| 117 | maximum.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.maximum.default\"] %0=linalg.generic(?,?,?){indexing_maps=[affine_m |
| 120 | min.dim | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.min.dim\"] %0 %1=linalg.generic(?,?,?){indexing_maps=[affine_map<(d |
| 121 | minimum.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.minimum.default\"] %0=linalg.generic(?,?,?){indexing_maps=[affine_m |
| 124 | mul.Tensor | HOST136 | f32 capture | wrong | 667 | out0[f32]: max_abs_err=0.00625001 |
| 125 | native_dropout.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.native_dropout.default\"] %0=ml_program.global_load(){global=@globa |
| 126 | native_group_norm.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.native_group_norm.default\"] %0 %1=linalg.generic(?,?){indexing_map |
| 127 | native_group_norm_backward.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for elementwise (f32) -> f32 body [arith.bitcast:i32; arith.constant:i32; arith |
| 128 | native_layer_norm.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.native_layer_norm.default\"] %0 %1=linalg.generic(?,?){indexing_map |
| 129 | native_layer_norm_backward.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.view.default\",\"aten.slice.Tensor\",\"aten.cat.default\",\"aten.na |
| 130 | ne.Scalar | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.ne.Scalar\"] %0=linalg.generic(?,?,?){indexing_maps=[affine_map<(d0 |
| 131 | ne.Tensor | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.ne.Tensor\"] %0=linalg.generic(?,?,?){indexing_maps=[affine_map<(d0 |
| 133 | nonzero.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.nonzero.default\",\"aten.sym_size.int\"] %0=scf.for(?,?,?,?):index[ |
| 135 | pow.Scalar | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no scalar lowering for math.powf : (f32,f32) -> f32 [as a mixed program: no device contract |
| 136 | pow.Tensor_Scalar | HOST136 | f32 capture | wrong | 437 | out0[f32]: max_abs_err=1.07812 |
| 137 | pow.Tensor_Tensor | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.pow.Tensor_Tensor\"] %0=linalg.generic(?,?,?){indexing_maps=[affine |
| 138 | prod.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.prod.default\"] %0=linalg.reduce(?,?){dimensions=array<i64: 0, 1>}: |
| 139 | prod.dim_int | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.prod.dim_int\"] %0=linalg.reduce(?,?){dimensions=array<i64: 1>}:ten |
| 140 | rand.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.rand.default\"] %0=ml_program.global_load(){global=@global_seed, op |
| 141 | randn.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.randn.default\"] %0=ml_program.global_load(){global=@global_seed, o |
| 142 | randperm.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.randperm.default\"] %0=ml_program.global_load(){global=@global_seed |
| 143 | reciprocal.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for elementwise (f32) -> f32 body [arith.constant:f32; arith.divf:f32; linalg.y |
| 148 | remainder.Scalar | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no scalar lowering for builtin.unregistered : (f32,f32) -> f32 [as a mixed program: no host |
| 149 | remainder.Tensor | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.remainder.Tensor\"] %0=linalg.generic(?,?,?){indexing_maps=[affine_ |
| 153 | resize_.default | HOST136 | f32 capture | wrong | 10 | N kernel outputs, N reference outputs |
| 154 | round.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no scalar lowering for math.roundeven : (f32) -> f32 [as a mixed program: no device contrac |
| 155 | rsqrt.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no scalar lowering for math.rsqrt : (f32) -> f32 [as a mixed program: no device contraction |
| 157 | scatter.src | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.scatter.src\"] %0=linalg.generic(?){indexing_maps=[affine_map<(d0,  |
| 158 | scatter.value | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.scatter.value\"] %0=linalg.generic(?){indexing_maps=[affine_map<(d0 |
| 159 | scatter_add.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.scatter_add.default\"] %0=linalg.generic(?){indexing_maps=[affine_m |
| 160 | scatter_reduce.two | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.scatter_reduce.two\"] %0=linalg.generic(?){indexing_maps=[affine_ma |
| 163 | sigmoid.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no scalar lowering for math.exp : (f32) -> f32 [as a mixed program: no device contraction i |
| 164 | sign.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for elementwise (f32) -> f32 body [arith.constant:f32; arith.constant:f32; arit |
| 165 | sin.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no scalar lowering for math.sin : (f32) -> f32 [as a mixed program: no device contraction i |
| 166 | sinh.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no scalar lowering for math.sinh : (f32) -> f32 [as a mixed program: no host lowering for m |
| 169 | sort.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.sort.default\"] %0=linalg.generic(?){indexing_maps=[affine_map<(d0, |
| 171 | sqrt.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no scalar lowering for math.sqrt : (f32) -> f32 [as a mixed program: no device contraction  |
| 177 | sym_is_contiguous.default | HOST136 | f32 capture | wrong | 6 | HOST-ONLY overload emitted accelerator opcodes (retired 6, static 6) |
| 178 | sym_numel.default | HOST136 | f32 capture | wrong | 6 | HOST-ONLY overload emitted accelerator opcodes (retired 6, static 6) |
| 179 | sym_size.int | HOST136 | f32 capture | wrong | 6 | HOST-ONLY overload emitted accelerator opcodes (retired 6, static 6) |
| 180 | sym_storage_offset.default | HOST136 | f32 capture | wrong | 6 | HOST-ONLY overload emitted accelerator opcodes (retired 6, static 6) |
| 181 | sym_stride.int | HOST136 | f32 capture | wrong | 6 | HOST-ONLY overload emitted accelerator opcodes (retired 6, static 6) |
| 182 | tan.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no scalar lowering for math.tan : (f32) -> f32 [as a mixed program: no host lowering for ma |
| 183 | tanh.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no scalar lowering for math.tanh : (f32) -> f32 [as a mixed program: no device contraction  |
| 184 | topk.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.topk.default\"] %0=linalg.generic(?){indexing_maps=[affine_map<(d0, |
| 185 | trunc.default | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no scalar lowering for math.trunc : (f32) -> f32 [as a mixed program: no device contraction |
| 187 | upsample_bilinear2d.vec | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.upsample_bilinear2d.vec\"] %0=linalg.generic(?){indexing_maps=[affi |
| 189 | var.correction | HOST136 | f32 capture | wrong | 1702 | out0[f32]: max_abs_err=0.05875 |
| 190 | var.dim | HOST136 | f32 capture | wrong | 1714 | out0[f32]: max_abs_err=0.015 |
| 192 | where.self | HOST136 | f32 capture | declined |  | declined-object: {"reason": "no lowering for [\"aten.where.self\"] %0=linalg.generic(?,?,?,?){indexing_maps=[affine_map< |

## FULL definition ('supported' = numerical AND host-compute AND instruction-trace)

**DEVICE57: 57/57 weak pass (RoCC retired + exact output) -> 57/57 meets the full definition.**  HOST136: n/a (kept as zero accelerator opcodes + correct output: 0/136); host-compute and trace checks do not apply.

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
