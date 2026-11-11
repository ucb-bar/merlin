# SmolVLA TorchAO gate32 intake

`compile_smolvla_gate32_torchao.py` binds the pretrained expert layer-0 gate
projection panel exported by model2MLIR to the existing Atlas typed
`quantize_act` and `qlinear` source operations. It checks the fixture archive
and receipt hashes, the source identity and 32×32×32 geometry, every FP8 code's
MXU1 domain, and both TorchAO operands against Atlas's independent BF16/E8M0
packer. The weight bytes are packed once by TorchAO and passed unchanged to
the compiled application. At invocation, Atlas packs the BF16 activation,
runs MXU1, and restores the signed exponents on device.

One run in the managed task compiled the 122/116 scale variant as two device
regions and two launches, with zero selected host numerical regions. The
original 121/115 variant also compiled through MXU1. Each compiled region has
one native image; the emitted receipt records their exact byte sizes, hashes,
input order, and selected placement. The producer-consumer activation codes
and exponent live in the application buffer across the two dispatches. Host C
performs bounded copies, admission, and dispatch; it does no layer arithmetic.

This is a **panel-specific typed intake**, not an automatic fusion of the
complete TorchAO FX graph. The generic graph still first refuses the
unannotated FP8 cast after the now-parsed two-sided clamp; it also contains
explicit dequantization and an F32 matmul. The typed Atlas intake selects a
different accumulation and output-rounding policy from TorchAO's F32 linear.
Neither model agreement nor board output is established by compilation. The
application path requires the DRAM-backed device I/O window; it must not be
sent to the current VMEM-only board runner. A further application proof must
bind the full TorchAO graph to these exact typed source operations, compare
Atlas model output with the original source layer, and qualify subsequent
device-resident epilogues.

Reproduce from the task root with an existing native snapshot and matching
`atlas-opt`/`atlas-emit` build:

```sh
PYTHONPATH=merlin/src:atlas-mlir/python python \
  merlin/examples/atlas/whole-model/compile_smolvla_gate32_torchao.py \
  --fixture model2mlir/workloads/smolvla/fixtures/gate32_mxu0_domain/panel.npz \
  --receipt model2mlir/workloads/smolvla/fixtures/gate32_mxu0_domain/receipt.json \
  --snapshot "$TMPDIR/gate32-snapshot" \
  --atlas-source atlas-mlir \
  --atlas-bin "$TMPDIR/atlas-build/bin" \
  --out "$TMPDIR/compiled-gate32"
```
