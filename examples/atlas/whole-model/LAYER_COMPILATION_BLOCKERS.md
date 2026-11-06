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

## π₀.₅ denoise: one expert decoder layer

[`probe_pi05_expert_layer.py`](probe_pi05_expert_layer.py) selects the real
OpenPI expert decoder layer 0. It supplies Meta hidden states
`[1,50,1024]`, additive attention mask `[1,1,50,1018]`, position IDs,
prefix key/value tensors `[1,1,968,256]`, and AdaRMS condition `[1,1024]`.
The wrapper executes the source layer's AdaRMS, RoPE, attention, gated
residuals, and MLP path. FXImporter emits Linalg with zero opaque calls.
The application compiler first refuses `op187r0`,
`source_f32_reduce_max_unqualified`, shape `[1,8,50]`.

The refused maximum is part of a **guarded additive-mask softmax**. In the
semantic request, `op184r0` adds a floating attention mask to the score matrix.
`op187r0` computes a maximum for the all-masked-row guard; `op196r0` computes
the normalization maximum; `op202r0` exponentiates the shifted scores;
`op205r0` sums them; `op209r0` divides; and `op213r0_s0` selects positive zero
for a guarded row. The existing ordinary row-softmax recognizer accepts
`op209r0`. The additive-mask recognizer rejects it because the mask addition
has the guard maximum as an outside consumer. The guarded recognizer expects a
Boolean mask selection rather than this floating additive-mask form. The
missing route is therefore a **single recognition and lowering contract for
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
The next compiler step must preserve the finite sentinel or explicitly prove
that the model's admitted masks never contain a fully excluded row and qualify
the precision change on the remaining rows. The isolated layer accepts the
mask as a dynamic f32 input, so that proof is not present at compile time.

This isolated layer bypasses the full graph's floating `cumsum`/`func.call`
frontend issue; that separate issue still blocks a complete π₀.₅ application.
The prefix vision path also needs its own patch-convolution route.

Reproduce with fresh paths:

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
