# SmolVLA TorchAO gate32 intake

Both scripts check the pretrained expert layer-0 gate panel's fixture archive
and receipt hashes, source identity and 32×32×32 geometry, FP8 codes, and both
TorchAO operands against Atlas's independent BF16/E8M0 packer. The weight
bytes are packed once by TorchAO and passed unchanged to Atlas.

## Connected resident tile

`compile_smolvla_gate32_resident.py` emits one 508-byte MXU1 image for the
122/116 variant. It includes VPU activation packing, MXU1 contraction, and a
VPU BF16 power-of-two output multiply. The packed FP8 activation and completed
MXU result occupy temporary device DRAM buffers **inside one launch**. The
compiler receipt checks that these values have no host-mediated intermediate
transfer. The immutable weight and exact BF16 scale are constant inputs.

The emitted `activation-bf16.bin` is the **physical** 2,048-byte Atlas input
tile: all 32 rows of columns 0–15, followed by all 32 rows of columns 16–31.
Load those bytes at `activation_input_address` in `intake.json`. The source
fixture's `source_activation_bf16_words` is logical row-major and must not be
written directly to that address. `intake.json` records both logical and
physical SHA-256 digests and declares `activation_input_layout` as
`bf16_pair_halves`. Feeding row-major BF16 into this ABI permutes the packed
FP8 activation and invalidates MXU1 output.

The resident graph's three primitive boundaries currently report
`caller_premise_unchecked` for their numerical domains. Its output scaling
uses selected BF16 multiplication; exact equivalence to `qlinear` exponent
restoration and TorchAO F32 linear is unproven. A separate [pinned RTL-model
replay](evidence/smolvla-gate32-native-mxu1-physical-model-v1.json) of this
508-byte image and the physical BF16 input checked two runs: the intermediate
packed bytes exactly match TorchAO's FP8 activation, and the final bytes match
an independent MXU1-cap448 plus BF16-scale oracle. Each run took 10,416 model
cycles. The result differs from the fixture's MXU0 oracle by 796 of 2,048
physical output bytes because it uses MXU1's selected accumulation policy.
This is a model result for one panel; no board execution is claimed.

## Two-launch typed application, retained as a diagnostic

`compile_smolvla_gate32_torchao.py` emits typed `quantize_act` and `qlinear`
source operations. The 122/116 and original 121/115 scale variants compile
through MXU1 as two accelerator regions. **They do not keep the intermediate
on Atlas.** The generated C reads the 1,024-byte packed activation and 4-byte
exponent into a host application buffer, then writes them back for the
contraction. The receipt reports at least 1,028 logical bytes each way;
physical I/O adds padding. Zero host numerical regions therefore does not
mean zero host traffic. Use the resident script for the no-pingpong tile.

This is a **panel-specific typed intake**, not an automatic fusion of the
complete TorchAO FX graph. The generic graph still first refuses the
unannotated FP8 cast after the now-parsed two-sided clamp; it also contains
explicit dequantization and an F32 matmul. The typed Atlas intake selects a
different accumulation and output-rounding policy from TorchAO's F32 linear.
Neither model agreement nor board output is established by compilation. The
resident and application paths both require the DRAM-backed device I/O window;
neither can be sent to the current VMEM-only board runner. A further application proof must
bind the full TorchAO graph to these exact typed source operations, compare
Atlas model output with the original source layer, and qualify subsequent
device-resident epilogues.

Reproduce from the task root with an existing native snapshot and matching
`atlas-opt`/`atlas-emit` build:

```sh
PYTHONPATH=merlin/src:atlas-mlir/python python \
  merlin/examples/atlas/whole-model/compile_smolvla_gate32_resident.py \
  --fixture model2mlir/workloads/smolvla/fixtures/gate32_mxu0_domain/panel.npz \
  --receipt model2mlir/workloads/smolvla/fixtures/gate32_mxu0_domain/receipt.json \
  --snapshot "$TMPDIR/gate32-snapshot" \
  --atlas-source atlas-mlir \
  --atlas-bin "$TMPDIR/atlas-build/bin" \
  --out "$TMPDIR/compiled-gate32"
```
