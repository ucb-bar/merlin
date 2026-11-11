# Resident compiler capacity toward the full gate

The qualified compiler-generated gate fraction is
[`gate_virtual_m64n64_k720`](fixtures/gate_virtual_m64n64_k720). It covers both
M32 blocks, all 50 valid rows, two distinct N32 outputs, and all 23 K32
panels. Its one-flag compile and exact full-VMEM two-run evidence are in
`GATE_M64N64_VIRTUAL_COMPILER.md`. The full gate is M50 × N2048 × K720.

## Qualified N128 resident slice

The checked source emitter now admits four distinct pretrained N32 tiles and
records an explicit `M50N128K720` source identity. The one-flag invocation is
`--atlas-bringup-no-dram --workload smolvla-gate-m50n128-k720`. Its
[fixture](fixtures/gate_virtual_m64n128_k720) binds the source request,
virtual IR, compiler image and two-run model receipt. The registered
`--atlas-compile` pipeline admitted 204,800 bytes of pinned slots in the
245,760-byte resident frame, with private spill range
`[0xB6000, 0xB7800)` (6,144 bytes) after all pinned slots. The 17,712-byte
image is below the selected 128 KiB physical IMEM limit and Merlin's
practical 64 KiB bringup cap. It contains zero DMA instructions. SHA-256:
`6e40f2e969eed83c6d2786e84a9bc64d091afcee3572518722b37b3171d4c4cb`.

Two pinned-model runs matched all eight independent MXU0 target outputs and
all 1,042,432 VMEM bytes outside the declared private spill range. Both runs
had identical full-VMEM hashes, took 41,743 cycles and retired 4,427
instructions: 110.39 valid MACs/cycle for 50 × 128 × 720 valid MACs. MXU0 and
VPU were busy 21,968/6,776 cycles (52.63%/16.23%). This qualifies source
identity, image capacity, exact arithmetic and scratch placement for N128,
but its spilling makes it slower than the N64 subgroup schedule. The earlier
[`admission probe`](fixtures/gate_m64n128_admission_probe.json) reused the N64
source label and remains separate historical evidence.

## N896 phase layout and resolved compiler address blocker

One immutable N896 weight bank and all outputs can fit in physical VMEM:

| Region | Byte range | Bytes |
| --- | --- | ---: |
| Reserved prefix | `0x00000..0x01000` | 4,096 |
| M64 padded BF16 input, K736 | `0x01000..0x18000` | 94,208 |
| N896 FP8 weights, K736 | `0x18000..0xB9000` | 659,456 |
| M64 padded BF16 outputs, N2048 | `0xB9000..0xF9000` | 262,144 |
| Remaining tail | `0xF9000..0x100000` | 28,672 |

The three weight phases would cover N896, N896, N256. The activation and
output regions stay resident. Only prequantized immutable weight bytes change
between phases, and output tiles are saved at stable global offsets. A
bounded N64 (or carefully chosen N128) image can execute each group so IMEM
does not grow with all N2048 outputs. The upload mechanism and latency have
not been verified by this compiler result.

The default Atlas virtual-slot verifier admits pinned inputs and outputs only
in bank 2, `0x84000..0xC0000`; its fixed PACK scratch overlaps the planned
weight bank. The opt-in `atlas.resident_full_vmem` contract resolves these
address conflicts: external slots use `0x01000..0xF9000`, PACK scratch uses
`0x00000..0x00800`, and private spills use `0xF9000..0x100000`. Ordinary
virtual/DMA and bank-2 resident programs retain their prior placement.
The source-derived 32-image N64 subgroup schedule and exact model receipts
are documented in [GATE_FULL_PHASE_COMPILER.md](GATE_FULL_PHASE_COMPILER.md).
The first harness transfers VMEM between fresh model cores; the separate
same-Core two-run receipt now proves resident numerical continuity across
all 32 halted IMEM reloads with only immutable weight uploads.
