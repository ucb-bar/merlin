# First composed-layer compiler refusals

These are diagnostic source-admission probes with Meta inputs and random-init
weights. They isolate compiler obligations before parameter staging or numerical
qualification. An emitted Linalg graph is **not** an executable Atlas layer.

## Gemma 2 2B decode: one decoder layer

[`probe_full_frontend.py`](probe_full_frontend.py) with
`--model gemma-decode --gemma-layers 1` exports a one-layer model at the selected
decode cache capacity of 160. FXImporter emits Linalg with zero opaque calls.
[`probe_atlas_application.py`](probe_atlas_application.py) refuses at
`op209r0_s0`, `source_f32_tanh_unqualified`, shape `[1,8,1,160]`, in the
attention soft-cap. This is the same semantic class as the full 26-layer
decode application's first refusal.

The scalar bridge preserves `math.tanh` as unqualified source math. Merlin's
selected RV64 libm host unary route currently covers `sin` and `cos`, while
Atlas's application policy has no selected tanh route. Merely replacing the
operation with `tanhf` would require a pinned supplier, finite-domain and
rounding qualification, and a comparison against the source's outputs. For
target performance, the preferred compiler work is to recognize the complete
attention soft-cap pattern and qualify a fused Atlas implementation, including
its scale, mask, softmax and value product. Any host route must be labeled and
timed as host work.

Reproduce from the managed task's `merlin/` worktree, using fresh output paths:

```sh
PYTHONPATH=../model2mlir:src ../.tmp/export-venv/bin/python \
  examples/atlas/whole-model/probe_full_frontend.py \
  --model gemma-decode --gemma-layers 1 --model2mlir ../model2mlir \
  --out ../.tmp/gemma-one-layer-decode-frontend.json
ATLAS_OOT_BIN_DIR=../.tmp/atlas-build/bin PYTHONPATH=src:../atlas-mlir/python \
  ../.tmp/venv/bin/python examples/atlas/whole-model/probe_atlas_application.py \
  --linalg ../.tmp/gemma-one-layer-decode-frontend.mlir \
  --snapshot ../.tmp/shape-sweep-postfrontend-v4/snapshot \
  --atlas-source ../atlas-mlir \
  --artifact ../.tmp/gemma-one-layer-decode-app-attempt \
  --out ../.tmp/gemma-one-layer-decode-app.json
```

### Counterfactual compiler reachability

The [bounded diagnostic receipt](evidence/gemma-one-layer-counterfactual-emit-v1.json)
shows what happens if the unqualified soft-cap tanh is provisionally sent to
host `tanhf`. This is an explicit **hypothesis**, not a selected math-library
supplier or a source-equivalent lowering. With a 64 MiB selected device I/O
window and an 8 GiB symbolic host arena, the one-layer compiler emits all 70
device regions and 162 host regions. The same artifact manifest was produced
twice byte for byte. It has not been linked or run.

The smaller-window failures explain these budgets. The default 256 KiB window
cannot fit the `[1,1,2304]` pointwise broadcast (at least 290 KiB of packed
buffers). At 512 KiB, the `[1,1,9216]` GELU wants 589,824 bytes each for its
packed input and output. At 2 MiB, the `[1,1,256000]` vocabulary division
wants 16,384,000 bytes for each of two inputs and its output. The 64 MiB run
then needs a larger symbolic host arena because the exported one-layer request
declares 5,031,376,404 input bytes, including two `[256000,2304]` FP32
tables. Their identical shapes do not prove they share storage. None of these
selected budgets establishes an Atlas board memory map.

To reproduce in the managed task, build a fresh native snapshot for that I/O
window, then run the probe with fresh paths:

```sh
ATLAS_OOT_BIN_DIR=../.tmp/atlas-build/bin PYTHONPATH=src:../atlas-mlir/python \
  ../.tmp/venv/bin/python - <<'PY'
import subprocess
from pathlib import Path
from atlas_mlir_native.binding import AtlasNativeBinding
from merlin.semantic_compiler.codegen import CodegenOptions, codegen_options
from merlin.semantic_compiler.snapshot import build_native_snapshot

revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
with codegen_options(CodegenOptions(io_memory_bytes=67108864)):
    build_native_snapshot(
        AtlasNativeBinding.profile(),
        destination=Path("../.tmp/gemma-one-layer-64m-snapshot-v1"),
        crate=Path("src/merlin/semantic_compiler/egg_bridge"),
        cargo_target_dir=Path("../.tmp/gemma-one-layer-cargo-target"),
        source_revision=revision,
    )
PY
ATLAS_OOT_BIN_DIR=../.tmp/atlas-build/bin PYTHONPATH=src:../atlas-mlir/python \
  ../.tmp/venv/bin/python examples/atlas/whole-model/probe_atlas_application.py \
  --linalg ../.tmp/gemma-one-layer-decode-frontend-v1.mlir \
  --snapshot ../.tmp/gemma-one-layer-64m-snapshot-v1 \
  --atlas-source ../atlas-mlir \
  --artifact ../.tmp/gemma-one-layer-counterfactual-repro-new \
  --out ../.tmp/gemma-one-layer-counterfactual-repro-new.json \
  --memory-bytes 8589934592 --io-memory-bytes 67108864 \
  --hypothetical-host-tanhf
```

The concrete next steps are to qualify an attention soft-cap lowering against
source values, map and bound the I/O window on the real platform, resolve the
large exported parameter storages, then run the emitted host and device graph
with real values. The current receipt counts as zero source-equivalent layers.

## π₀.₅ denoise: one expert decoder layer

[`probe_pi05_expert_layer.py`](probe_pi05_expert_layer.py) selects the real
OpenPI expert decoder layer 0. It supplies Meta hidden states
`[1,50,1024]`, additive attention mask `[1,1,50,1018]`, position IDs,
prefix key/value tensors `[1,1,968,256]`, and AdaRMS condition `[1,1024]`.
The wrapper executes the source layer's AdaRMS, RoPE, attention, gated
residuals, and MLP path. FXImporter emits Linalg with zero opaque calls.
The application compiler without the new conditional mask selection first
refuses `op187r0`,
`source_f32_reduce_max_unqualified`, shape `[1,8,50]`.

The refused maximum is part of a **guarded additive-mask softmax**. In the
semantic request, `op184r0` adds a floating attention mask to the score matrix.
`op187r0` computes a maximum for the all-masked-row guard; `op196r0` computes
the normalization maximum; `op202r0` exponentiates the shifted scores;
`op205r0` sums them; `op209r0` divides; and `op213r0_s0` selects positive zero
for a guarded row. The existing ordinary row-softmax recognizer accepts
`op209r0`. The additive-mask recognizer rejects it because the mask addition
has the guard maximum as an outside consumer. The guarded recognizer expects a
Boolean mask selection rather than this floating additive-mask form. At that
checkpoint the missing route was a **single recognition and lowering contract for
the whole guarded additive-mask region**, with mask-value and all-masked-row
admission, not a standalone maximum kernel.

The pinned OpenPI PyTorch source makes this more specific. Its
`_prepare_attention_masks_4d` uses **finite** `-2.3819763e38`, whose f32 code is
`0xff333332`, for excluded positions; it does not use negative infinity. The
[source-pinned Torch probe](evidence/pi05-mask-sentinel-probe-v1.json) checks
that two fully excluded scores yield `[0.5, 0.5]`, while the graph's
negative-infinity maximum guard remains false. The current Atlas additive-mask
policy admits only exact `0`/`-inf` and rejects fully masked rows; its Boolean
guarded policy selects zero for fully masked rows. Neither can be substituted
for this source pattern without changing the mask and empty-row behavior.
Any selected route must preserve the finite sentinel or explicitly prove
that the model's admitted masks never contain a fully excluded row and qualify
the precision change on the remaining rows. The isolated layer accepts the
mask as a dynamic f32 input, so a runtime admission check remains necessary.

This isolated layer bypasses the full graph's floating `cumsum`/`func.call`
frontend issue; that separate issue still blocks a complete π₀.₅ application.
The prefix vision path also needs its own patch-convolution route.

### Conditional finite-mask compiler route

The [diagnostic receipt](evidence/pi05-one-expert-layer-finite-mask-emit-v1.json)
records a stricter route for this exact source pattern. Merlin recognizes the
complete guarded additive-mask softmax, including both maxima and the final
guard. The generated host packing admits only f32 `0x00000000` and the pinned
finite `0xff333332` sentinel, checks bounded score conversion, and rejects a
fully excluded row **before any device I/O**. This deliberately narrows the
dynamic input domain; the source would instead return nonzero probabilities
for a fully excluded row. The selected Atlas device program remains the
nonempty masked BF16 row-softmax.

With a 64 MiB selected device I/O window and an 8 GiB symbolic host arena,
the one-expert-layer diagnostic emits 48 device and 131 host regions. Region
117 is the finite-mask softmax. Its artifact manifest and combined C source
both rebuilt byte for byte. The emitted C has not been linked or run with the
source layer's values. Scores and masks have not been staged, and FP8 scale
exponents are synthetic zeros; no model-level quality or physical memory
mapping follows from this result. The ledger still counts **zero**
source-equivalent layers.

The [pinned OpenPI denoise-mask check](evidence/pi05-denoise-mask-domain-v1.json)
establishes a stronger fact for masks **generated by the full source model**.
OpenPI marks all 50 suffix action tokens valid, gives them the same cumulative
attention marker, and applies a `<=` attention rule. Consequently every suffix
query keeps all 50 suffix columns for any prefix padding pattern. Executing
the pinned source mask functions with four extreme prefix patterns confirms
minimum allowed counts of 50, 1,018, 51, and 534 per row; all observed f32 mask
codes are `0` or `0xff333332`. This is a source-construction proof, not a
checkpoint or compiled-layer run. The isolated layer still accepts an arbitrary
external mask, so its runtime guard must stay.

The [source-value host packing probe](evidence/pi05-expert-softmax-prepare-v3.json)
reconstructs the exact 407,200 source attention scores from the captured Q/K
projection outputs and prefix key, then matches the source report's score
range and BF16 softmax proxy statistics exactly. It extracts and compiles the
generated `region_117` C admission and packing functions. They accept the
seeded source mask and scores, produce all expected BF16 score and keep codes,
and reject an invalid mask code, a fully excluded row, and a NaN score. The
packaged receipt retains the source score/mask and packed byte hashes. This
closes the host admission check for this one seeded input.

The [same compiled softmax region](REAL_EXPERT_SOFTMAX.md) has now run on
`npu_model` with those source-derived bytes. Its two cold samples match at
7,073,477 model cycles, and an independent generated-C pack/scatter check
verifies all 407,200 output cells. Device probability rows sum to
1.015–1.072, while source rows sum to about 1.0. The composed layer remains
unexecuted; numerical qualification of this softmax policy is the next gate.

The [checkpoint source-layer probe](evidence/pi05-expert-checkpoint-source-v1.json)
now converts all 11 expert layer-0 parameters from the verified public Orbax
checkpoint, independently checks Q/K/V/O and MLP weight layouts, and executes
the pinned PyTorch layer with seeded synthetic hidden state, conditioning, and
prefix KV. The 50×1,018 mask admits 534 columns per row; the output is finite.
The source attention score range is −23.05 to 13.78. BF16 score rounding alone
changes softmax probabilities by up to 0.00914 absolute on this synthetic
input; that is a proxy, not an Atlas softmax result. The receipt pins input,
weight, and output hashes. This is the source reference
for the next comparison, with no Atlas layer execution or source-equivalence
qualification yet.
The receipt also sweeps independent E8M0 activation and weight exponents for
all seven expert projections using pinned RTL FP8 pack/unpack and ideal float
matrix multiplication after unpack. Baseline relative RMS format error ranges
from 0.55% to 3.67% across those projections, with no baseline saturation
candidates. The activations are synthetic and the numbers are not composed
layer error or device cycles.
The [ordered input fixture](evidence/pi05-expert-application-input-fixture-v1.json)
now binds the source values to the generated
[one-layer C ABI](evidence/pi05-expert-application-c-v1.json): 18 inputs,
96,792,288 bytes, and one hashed source output. Every shape and dtype was
checked against the compiler manifest; all 18 binary files were independently
rehash-verified in the managed task's `.tmp/`. This closes the input-staging
step. The generated C still needs a bound math archive, platform contexts,
device dispatch, and output comparison before any layer-level latency or
accuracy claim.
The generated combined C also compiles to an RV64GC/LP64D object; its
[receipt](evidence/pi05-expert-rv64-object-v1.json) lists the remaining
`cosf`, `sinf`, `memcpy`, and `memset` link symbols. This is a host codegen
check, not QEMU or `npu_model` execution.

Reproduce with a fresh snapshot built under
`CodegenOptions(io_memory_bytes=67108864)` and the current Merlin source
hashes, then run the probe with fresh output paths:

```sh
ATLAS_OOT_BIN_DIR=../.tmp/atlas-build/bin PYTHONPATH=src:../atlas-mlir/python \
  ../.tmp/venv/bin/python examples/atlas/whole-model/probe_atlas_application.py \
  --linalg ../.tmp/pi05-one-expert-layer-frontend-v1.mlir \
  --snapshot ../.tmp/pi-one-layer-finite-mask-64m-snapshot-v1 \
  --atlas-source ../atlas-mlir \
  --artifact ../.tmp/pi-one-layer-finite-mask-repro-new \
  --out ../.tmp/pi-one-layer-finite-mask-repro-new.json \
  --memory-bytes 8589934592 --io-memory-bytes 67108864 \
  --finite-guarded-additive-mask
```

The next numerical gate is to stage real expert-layer scores and masks, check
the bounded score conversion, and compare the complete layer output against
OpenPI. If an external caller supplies a fully excluded row, this selected
route rejects it; a source-preserving route for that input needs another policy.

Reproduce the original first refusal with fresh paths:

```sh
../.tmp/pi05-venv/bin/python \
  examples/atlas/whole-model/probe_pi05_mask_semantics.py \
  --openpi-source ../.tmp/openpi_source \
  --out ../.tmp/new-pi05-mask-sentinel-probe.json
PYTHONPATH=../.tmp/openpi_source/src:../model2mlir:src \
  ../.tmp/pi05-venv/bin/python \
  examples/atlas/whole-model/probe_pi05_expert_layer.py \
  --model2mlir ../model2mlir --openpi-source ../.tmp/openpi_source \
  --out ../.tmp/pi05-one-expert-layer-frontend.json
ATLAS_OOT_BIN_DIR=../.tmp/atlas-build/bin PYTHONPATH=src:../atlas-mlir/python \
  ../.tmp/venv/bin/python examples/atlas/whole-model/probe_atlas_application.py \
  --linalg ../.tmp/pi05-one-expert-layer-frontend.mlir \
  --snapshot ../.tmp/shape-sweep-postfrontend-v4/snapshot \
  --atlas-source ../atlas-mlir \
  --artifact ../.tmp/pi05-one-expert-layer-app-attempt \
  --out ../.tmp/pi05-one-expert-layer-app.json
```

## Completion gate for either layer

An application artifact alone would still be diagnostic. A source-equivalent
layer result needs real input and parameter bytes, explicit E4M3/E8M0/BF16
scale admission, exact program words and host dispatch, checked output error
against the source layer, actual DMA by operand, and `npu_model` model cycles.
RTL comparison then uses the same program and bytes with its memory
configuration recorded. Until those receipts exist, the all-layer ledger's
latency and utilization fields remain null.
