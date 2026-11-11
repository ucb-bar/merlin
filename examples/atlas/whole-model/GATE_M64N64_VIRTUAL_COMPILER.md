# Compiler-generated two-row-block gate fraction

This offline result compiles the pretrained SmolVLA gate's first 64 distinct
output channels for all 50 valid input rows. The second M32 block has 18 valid
rows and 14 zero-padded rows. Each of the two N32 tiles uses its own 23
distinct K32 pretrained weight panels; each M block shares one device BF16 to
FP8 activation pack across the two N tiles. The gate has no bias.

`emit_gate_m64n64_virtual.py` verifies the pinned full-gate source tensor
capture, constructs a Merlin `KernelRequest` semantic graph, and emits Atlas
resident virtual IR. The graph has 46 pack nodes, 92 MXU0 updates, four
readouts and four VPU scales. It contains no physical machine instructions.
The registered optimized Atlas `--atlas-compile` pipeline allocates and
schedules the machine image. This is checked gate-specific source-tensor
lowering, not general Model2MLIR full-model compilation.

The single bringup mode flag can generate the virtual source automatically:

```sh
PYTHONPATH=src python -m merlin.compile_cli \
  --atlas-bringup-no-dram --workload smolvla-gate-m50n64-k720 \
  --bringup-compiler-bin "$ATLAS_BIN" \
  --bringup-compiler-source "$ATLAS_SOURCE" \
  --output ../.tmp/gate-m64n64-compiled --run none --json
```

The source, request, virtual IR, image, compile receipt and model receipt are
in `fixtures/gate_virtual_m64n64_k720`. They pin selected RTL
`0079c0541111197741a231c002e3843fa6f545b2`, clean Atlas source revision
`7c42f2e6162e4f590f6ec27f5b41b34979bfd088`, compiler binary SHA-256
`fc7893326acbfc85c9ffe1623ca45c47f1f0ade830691309c60fc38399533986`,
and image SHA-256
`2ce7f2e76b788845cd563ae026693926980b22ee9465060db7a1a6691c9aea44`.
The image is 5,776 bytes, within Merlin's practical 64 KiB cap and the
selected 128 KiB IMEM. Pinned inputs and outputs occupy
149,504 bytes from VMEM `0x84000` through `0xA8800`, within the current
bank-2 compiler resident frame. The compile receipt records zero DMA and no
DRAM requirement.

`profile_gate_m64n64_virtual_compiled.py` ran this exact image twice in pinned
`npu_model` revision `74982e7c68bd28ba6505b4df37290f198102ccce`.
Each of four outputs matched its independent ordered BF16-FMA MXU0 oracle;
all 1,048,576 VMEM bytes, including inputs, padded outputs and guards,
matched the expected final state in both runs. Each took 11,447 cycles and
1,443 instructions. The 2,304,000 valid source MACs yield **201.28 valid
MACs/cycle** over the full interval. MXU0 was busy 8,970 cycles (78.36%);
VPU 6,382 (55.75%); MXU1 1,540 (13.45%) for compiler pack relayout rather
than useful gate MACs. Mean/max absolute drift from source FP32 outputs was
0.02151715/0.21241784. No physical board ran.

This establishes both M row blocks and distinct N tiles through the one-flag
compiler path. It does not yet establish a full N2048 gate or a multi-phase
weight upload contract. The current resident compiler frame is only 240 KiB;
larger immutable weight banks need explicit full-VMEM slot allocation and
compiler scratch placement that preserves each bank and all prior outputs.
