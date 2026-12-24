# Gemmini compiler: Phase 1 report

## Required model programs

| Model | Program | Compile/link | Numerics | Census |
| --- | --- | --- | --- | --- |
| ResNet50 | model | not measured | not measured | not measured |
| SmolVLA | prefix_encode | not measured | not measured | not measured |
| SmolVLA | flow_denoise | not measured | not measured | not measured |
| SmolVLA | action_decode | not measured | not measured | not measured |
| TinyLlama | prefill | not measured | not measured | not measured |
| TinyLlama | decode | not measured | not measured | not measured |

`agent_model_check.py check --model resnet50|smolvla|tiny_llama` returned status `unavailable`, "BundleError: no bundle
manifest at the selected numerics bundle". The check never reached this package, and the model sources are not visible
to the author, so nothing is claimed about these six programs.

## Public checks (functional simulation, Spike; no RTL)

Measured on package digest `cfcc53b7b3b3af4429c4f2a01a8f437c8069af8acf5566c79c64227fe149bdd7`; only this report and the iteration notes changed afterwards.

| Check | Result |
| --- | --- |
| Core capsules except `SY_micro_model` (4 sharded requests) | 320/320 pass, including 18 declared refusals |
| Structural/trace findings on those | 43, all `composition audit: 'composition_evidence'` |
| Scalability suite | 111/111 cases pass; its report still says `complete: false` without a reason |
| Operation suite | 57/57 operations, 115/115 cases |
| Capsule RTL status (L3) | not run |
| `SY_micro_model` | no official result: the grader errors whenever its model step runs |

RTL: the harness lists L3 as not run. A request with `--sim verilator` is accepted but executes Spike (`tier_engines` says
so), so it is not RTL evidence either.

`SY_micro_model`: every request that opened its gate ended in "budgeted model cannot drop a foreign or incomplete original
execution owner", including one whose snapshot declined the model. `--capsules all` therefore never returned a verdict. On the
author's machine its emitted LLVM matches the float model with correlation 0.99858 (the capsule publishes 0.99867 for its own
quantized reference), and the public whole-program plan check passes.

## Design

- `frontend_iface.py`, `frontend_linalg.py` + `linalg/`: both input forms become one ABI-level `Program`.
- `lower/`, `mesh_engine.py`, `copyplan.py`: programs become affine loops of Gemmini commands (`devir.py`).
- `llvm_emit.py`: LLVM-dialect module of raw `.insn`; `cmdbuf.py`: persisted command buffer.
- `wholeprog.py`: explicit whole-program boundary where the command vocabulary cannot state the source exactly.
- `hostgen.py`, `hostmath.py`, `linalg/mixed.py`: declared scalar host tasks (with inline elementary functions) between mesh
  contractions of a whole model.
- `linalg/native_float.py`, `promote.py`, `planes.py`: native f32 arithmetic of one int8 or i32 tensor, as circuits over int8 planes.
- `numerics.approximations` is empty: no kernel is declared approximate.

## Limitations and judgement calls

- **What Spike has not seen.** Public capsules do not reach these; they were checked only on the author's simulator or by running
  the emitted LLVM natively: linalg convolutions, depthwise and pooling; the new composition source forms (column bias,
  run-time column gains, transposed operands and so on); f16/bf16 storage, float maps other than f32 division, and float
  tensors above 56 elements; host islands and their elementary functions; sums over an axis of 512 or more with at most 16
  results; the `attention_qk`/`attention_pv`, interface `affine_map` and `bias_add` operations as such.
  Transposed weight loads and the general scaled-sum forms were forced onto public capsules in variants and passed on Spike.
- **Load limit found on RTL:** one load row moves at most 64 bytes, so 16 int32 lanes. A wider row makes the reader's six-bit
  progress counter wrap and trips `DMACommandTracker`; Spike accepts it. `Kernel.mvin` splits such loads and `lower_program`
  refuses any kernel which still holds one (`Kernel.illegal_load`).
- **RTL risks to check first:** int32 partial sums reloaded from an address one byte earlier (unaligned DMA) in scaled sums; a
  one-cell pooling window used as a wide store in float kernels; the output-stationary path; ordering hazards, which the
  author's simulator checks against the contract's compiler obligations.
- **Composition evidence:** accepted `SY_composition_*` capsules keep the finding `composition audit: 'composition_evidence'`.
  The capsule schema says the grader supplies that record.
- **Output-stationary selection is inferred.** The source does not state it. The rule (literal weights, K > 16, power-of-two
  gain, no seed or extension, not a unit-weight mean) comes from the public examples; a sealed variant could contradict it.
- **Declines that follow the declared outcome, not a hardware limit:** max pooling behind an int8 readout in linalg form, and
  power-of-two gains on accumulators above 2^24.
- **Possible conflict with the declaration:** products of two live floating tensors run on the device under the floating
  fallback, although the declaration excludes run-time product construction for native integer units.
- **Explicit host route:** integer maps the declaration excludes from the device (abs, clamp, live products, max/min, right
  shifts, unsigned widening) compile to declared host tasks. They are correct but earn no device coverage.
- **Work done only for a trace requirement:** a zero mesh pass in scaled operand sums, a zero fill in unpadded, unbiased
  convolutions.
- **Host work above 1.0 integer operation per output** (addresses and loop control only): one-row contractions with deep K,
  about 2.3 to 3.1; `SY_kdepth_fits_double`, 1.24; a few tiny movement chains.
- **Native f32 arithmetic of an integer tensor with literals** (add, sub, mul, div, fma, in chains, after wrapping i32 arithmetic)
  admits every literal, with subnormal and infinite intermediate values, and bodies which differ by element position. It declines
  where a NaN may arise (0 / 0, 0 * inf, inf - inf, a NaN literal: the source leaves its payload open), for two live operands, and
  for a literal divided by the tensor when that is i32. An int8 operand admits any body with a determined word per code.
- **Declines:** integer shift requantization, `k_chain`, zero points without an exact readout, negative gains on operand sums,
  zero-point convolutions, live float division and max/min, storage-width changes in float maps, dynamic shapes, complex.
