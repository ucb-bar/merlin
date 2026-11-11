# Compiler-generated gate subgroup in the full VMEM layout

`emit_gate_full_phase_virtual.py` reads the pinned pretrained M50×N2048×K720
gate capture. For one `(phase, group)` it checks every source tensor hash,
constructs a Merlin semantic `KernelRequest`, and emits Atlas virtual IR with
`atlas.resident_vmem` and the opt-in `atlas.resident_full_vmem` address
contract. The registered optimized Atlas `--atlas-compile` pass allocates and
schedules physical instructions. There are no hand-scheduled machine ops in
the source. This is checked gate-specific source-tensor lowering, not a
general Model2MLIR full-model compiler. No physical board ran.

The three immutable FP8 weight uploads cover 28, 28 and 8 N32 tiles
(N896/N896/N256). Each phase uses the same VMEM weight bank. The 46 BF16
activation tiles stay at `0x01000..0x18000`; the largest weight bank occupies
`0x18000..0xB9000`; all 128 M32×N32 output tiles have stable global addresses
in `0xB9000..0xF9000`. PACK scratch is in `0x00000..0x00800` and compiler
private spills are limited to `0xF9000..0x100000`. Each N64 subgroup uses
two distinct pretrained N32 weight tiles and writes four M/N output tiles,
including the 18 valid rows of the second M32 block. The gate has no bias.

The first subgroup has an exact pinned receipt in
[`fixtures/gate_full_phase_p0g0_n64`](fixtures/gate_full_phase_p0g0_n64).
Its 5,764-byte program SHA-256 is
`2f78f98f70817bf064177540d625cb60b47fc02e126f5719e4d3bcd975231c29`.
The source receipt binds the request, virtual IR, addresses, staged BF16
activations, two active distinct FP8 weight tensors, and four independent
MXU0 ordered BF16-FMA target oracles. The compiler receipt pins clean Atlas
source revision `13d1cd4`, selected RTL
`0079c0541111197741a231c002e3843fa6f545b2`, the compiler executable
hash, the 1 MiB VMEM/64 KiB practical program budgets, and zero DMA.

`profile_gate_full_phase_p0g0.py` staged the **entire distinct N896 weight
bank** (659,456 bytes) and initialized the **entire persistent M64×N2048
output region** (262,144 bytes). Two pinned `npu_model` runs matched the four
target outputs and every byte from `0x00800` through `0x100000`, including
all inactive weights, outputs and guards. The excluded 2 KiB is private PACK
scratch; this subgroup used no private spill words. Both runs took 11,416
cycles and 1,440 instructions, with zero DMA. Valid M50×N64×K720 work was
2,304,000 MACs, or **201.82 valid MACs/cycle**. MXU0/VPU busy cycles were
8,970/6,382 (78.57%/55.91%). Mean/max absolute error against source FP32
gate output was 0.02151715/0.21241784.

The main merged compiler worktree independently recompiled this same
virtual/source pair with Merlin's enforced 65,536-byte pipeline budget.
It reproduced the exact 5,764-byte program SHA-256, then matched the
independent target and full guarded VMEM twice at 11,416 cycles. Its
[compile](fixtures/gate_full_phase_p0g0_n64/main_branch_compile_receipt.json)
and [model](fixtures/gate_full_phase_p0g0_n64/main_branch_model_receipt.json)
receipts bind the current compiler binary/source and budgeted pass option.

Reproduce from the managed Merlin task. The bringup flag is the only
target/config mode switch; the phase/group arguments choose source slices.
Use fresh output directories:

```sh
PYTHONPATH=src python examples/atlas/whole-model/emit_gate_full_phase_virtual.py \
  --fixture-npz examples/atlas/whole-model/fixtures/gate_full_m50n2048/tile.npz \
  --fixture-receipt examples/atlas/whole-model/fixtures/gate_full_m50n2048/receipt.json \
  --phase 0 --group 0 --out-dir ../.tmp/gate-phase0-group0-source

PYTHONPATH=src python -m merlin.compile_cli \
  --atlas-bringup-no-dram --workload smolvla-gate-full-phase-n64 \
  --bringup-virtual-ir ../.tmp/gate-phase0-group0-source/virtual.mlir \
  --bringup-source-receipt ../.tmp/gate-phase0-group0-source/receipt.json \
  --bringup-compiler-bin "$ATLAS_BIN" --bringup-compiler-source "$ATLAS_SOURCE" \
  --output ../.tmp/gate-phase0-group0-compiled --run none --json
```

The bounded subgroup proof establishes this full-VMEM layout and one
phase-addressed output group. It does not by itself establish all 32 subgroup
launches, all 2,048 outputs, or phase transitions. Those require a separate
multi-launch exact model receipt.
