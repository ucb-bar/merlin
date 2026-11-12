# SmolVLA Atlas execution contract

The pretrained source checkpoint and observed tensor values determine TorchAO's
E8M0 code for each contraction operand. TorchAO packs immutable weights once;
the deployed Atlas program must pack each runtime BF16 activation on its VPU,
run the contraction on MXU0 or MXU1, restore the output scale on Atlas, and
consume that output without returning it to a host numerical operator. RoPE
may be an explicit input-preparation exception. A source-level TorchAO graph
is not itself evidence that these steps were fused into a device program.

For the first expert gate 32×32×32 panel, `model2mlir` records an MXU0-domain
TorchAO fixture at `workloads/smolvla/fixtures/gate32_mxu0_domain/` with E8M0
codes 122/116. The complete packed activation and weight tensors fit MXU0's
currently admitted finite-normal FP8 domain. This proves only the format
boundary. The raw MXU output and the scale restoration need target-model and
board qualification before this becomes a device-resident source projection.

The current Merlin application ABI places every compiled region boundary in
host memory. A layer split into multiple device regions will stage intermediate
tensors there; an accelerator wrapper may also perform input conversion in C.
For any emitted application, run:

```sh
python examples/atlas/whole-model/audit_device_residency.py \
  --artifact /path/to/application --out "$TMPDIR/residency.json" \
  --require-no-known-host-work
```

The audit binds to the published region list and reports host regions,
inter-region tensor edges, and known host precision conversions in accelerator
wrappers. Passing it is a necessary placement check, not a certificate of
Atlas-only numerical execution: other wrapper arithmetic and the physical
program must be inspected separately. A layer claim additionally
requires an exact source-bound weight and input receipt, target arithmetic
comparison, and measured cycles/instructions with MXU0/MXU1/VPU activity.

A post-merge application compile of one selected 2×3×4 contraction confirmed
that codes 121/117 reach the generated C boundary after the scale-propagation
fix. Its `native_export.precision_conversion` is true: the wrapper packs F32
operands on the host, even though the region is marked `accelerator`. The audit
correctly rejects that artifact with one known host precision conversion.
Consequently this application route cannot yet substantiate the requested
Atlas-only layer execution. The native gate32 MXU0→VPU program is the path
under qualification for an actual device-resident tile.

The [runtime-pack VMEM image](gate32_runtime_pack_vmem.mlir) now has one
guarded SoC board pass using a captured BF16 activation, TorchAO-packed
immutable FP8 weight, VPU activation pack, MXU0, and VPU output scaling in
one program. Its 168-byte image used no DMA; all 256 packed activation words
and 512 BF16 output words matched, and the entire 1,538-word protected VMEM
range was restored. The [board result](../../../../atlas-mlir/examples/handoff/board_suite/GEMM32_FILE_DRIVEN.md)
records 1,091 sampled cycles and 33 instructions. This qualifies one tile;
connected projections and layers still need device-resident tiling and
numerical checks.

The separate [two-panel interleaved image](gate32_two_panel_interleaved.mlir)
also passed one guarded SoC run with two exact BF16 outputs, 1,393 sampled
cycles, 46 instructions, and complete 2,050-word VMEM restoration. The pinned
model measured 66 cycles of concurrent MXU0/VPU work and 127 fewer cycles
than its serial schedule. The [board record](../../../../atlas-mlir/examples/handoff/board_suite/GEMM32_FILE_DRIVEN.md)
reports the interleaved run; its serial comparison was model-only. This test
uses prepacked FP8 inputs to isolate scheduling from runtime quantization.
