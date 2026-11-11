# Compiler-generated mixed-MXU gate fraction

This bounded offline ablation compiles the pretrained SmolVLA gate's first
64 distinct output channels for all 50 valid rows and all 23 K32 panels.
The M32 tail has 18 valid and 14 zero-padded rows. The first N32 tile runs on
MXU0 and the second on MXU1, for both M blocks. Their weights are distinct
source-derived pretrained tiles. The activation is packed from resident BF16
on the VPU. The gate has no bias.

`emit_gate_m64n64_virtual.py --mixed-units` builds a checked Merlin semantic
request and Atlas resident virtual IR. It assigns MXU0 the ordered BF16 FMA
policy and MXU1 its separate anchored integer IPT cap448 policy. The virtual
IR has no physical instruction template. The registered optimized
`--atlas-compile` pipeline generates and schedules the machine image. This
is gate-specific source-tensor lowering, not general full-model compilation.

The user-facing bringup target/config switch remains one flag:

```sh
PYTHONPATH=src python -m merlin.compile_cli \
  --atlas-bringup-no-dram --workload smolvla-gate-m50n64-mixed-k720 \
  --bringup-compiler-bin "$ATLAS_BIN" \
  --bringup-compiler-source "$ATLAS_SOURCE" \
  --output ../.tmp/gate-m64n64-mixed-compiled --run none --json
```

The [fixture](fixtures/gate_virtual_m64n64_mixed_k720) contains the semantic
request, virtual IR, source/compile receipts, image, and model receipt. It
pins RTL `0079c0541111197741a231c002e3843fa6f545b2`, clean Atlas source
`7896da8066f71efbf2115c8fd60a74b2eb705b00`, compiler binary SHA-256
`6be8e4adf6ca0c7b8c9fedffd09ba96f6cf18defad773b3a8d4560767af1c294`,
and image SHA-256
`40b63450c9d4730cf0b235758ed0bd7cfd3305c4af21f0cddf7b9cfe865518b8`.
The image is 5,704 bytes, below Merlin's 64 KiB practical IMEM cap. It has
zero DMA instructions and no DRAM requirement. Emitted machine metadata
contains exactly 46 MXU0 and 46 MXU1 matmuls, corresponding to 23 K panels
for each unit in each M block.

`profile_gate_m64n64_virtual_compiled.py --mixed-units` ran the image twice
on pinned `npu_model` revision
`74982e7c68bd28ba6505b4df37290f198102ccce`. All four output tiles
matched their independent target arithmetic oracle byte for byte: MXU0's
ordered BF16 FMA oracle and MXU1's anchored integer IPT cap448 oracle. Both
runs matched all 1,048,576 final VMEM bytes, including padded outputs and
guards. No private spill bytes were needed. Both took 10,061 cycles and 1,425
retired instructions. The 2,304,000 valid source MACs yield **229.00 useful
MACs/cycle** over the complete interval. MXU0/MXU1/VPU were busy
7,546/3,194/6,382 cycles (75.00%/31.75%/63.43%); the engines overlapped
for 1,764 MXU0+MXU1 cycles. Busy duty includes weight push/pop and is not
pure systolic active-MAC duty. Mean/max absolute error against source FP32
is 0.01872096/0.16622472 for this mixed arithmetic policy. No board ran.

The same M64/N64 source fraction on MXU0 alone took 11,447 cycles and
201.28 useful MACs/cycle. Mixed units improve complete-interval useful
throughput by 13.8%. The numerical outputs differ from the MXU0-only
target because MXU1 has a distinct arithmetic policy; equality is asserted
against the correct oracle for each unit. This ablation does not replace the
all-MXU0 full-gate reference or establish mixed-unit full-gate continuity.
