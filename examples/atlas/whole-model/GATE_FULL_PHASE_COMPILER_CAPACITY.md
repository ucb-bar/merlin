# Resident compiler capacity toward the full gate

The qualified compiler-generated gate fraction is
[`gate_virtual_m64n64_k720`](fixtures/gate_virtual_m64n64_k720). It covers both
M32 blocks, all 50 valid rows, two distinct N32 outputs, and all 23 K32
panels. Its one-flag compile and exact full-VMEM two-run evidence are in
`GATE_M64N64_VIRTUAL_COMPILER.md`. The full gate is M50 × N2048 × K720.

## Bounded N128 admission probe

A temporary, **probe-only** copy of the M64/N64 emitter with four rather than
two distinct N32 tiles compiled through the same registered `--atlas-compile`
pipeline. It admitted 204,800 bytes of pinned input/output slots in the
current 245,760-byte resident frame, plus 6,144 bytes of compiler spill space.
The compiler reported `frame_words_used=52736` of 61,440 and 122 MXU
accumulator saves plus 122 restores. Its 17,712-byte image is below both
the 64 KiB practical Merlin bringup cap and the selected compiler's 128 KiB
physical IMEM capacity. The former 8 KiB generated-program restriction was
removed. It contains zero DMA
instructions. SHA-256:
`6e40f2e969eed83c6d2786e84a9bc64d091afcee3572518722b37b3171d4c4cb`.

Two pinned-model runs of that exact probe image matched all eight independent
MXU0 target outputs and every VMEM byte outside its compiler-declared private
spill range `[0xB6000, 0xB7800)`; both runs had identical full-VMEM hashes.
The spill range is after all pinned slots. Each run took 41,743 cycles and
4,427 instructions, or 110.39 valid MACs/cycle for 50 × 128 × 720 valid MACs.
MXU0 and VPU were busy 21,968/6,776 cycles (52.63%/16.23%). This is a
capacity and correctness probe, **not a released N128 workload**: its
temporary emitter reused the N64 source-identity label, and its bytewise
target comparison excludes the declared private spill range. The result also
shows that simply widening the virtual graph causes heavy spilling and worse
useful throughput. A qualified N128 release needs an N128 semantic identity,
per-tile fixture receipt, and stable scratch contract. Its bounded evidence is
in [`gate_m64n128_admission_probe.json`](fixtures/gate_m64n128_admission_probe.json).

## Exact N896 phase admission blocker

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

The current Atlas virtual-slot verifier admits pinned input/output addresses
only in the bank-2 spill frame: words `135168..196608`, bytes
`0x84000..0xC0000`, just 245,760 bytes. A single N896 phase needs 1,015,808
bytes of live input, weight and persistent output addresses before private
scratch. Thus a full phase cannot pass the current verifier even though its
physical layout fits 1 MiB. Separately, the fixed PACK scratch addresses
`packWord=32768` and `packRelayoutWord=33024` map to `0x20000` and `0x20400`,
inside the proposed immutable weight bank. These are concrete address
conflicts, not a source-shape problem.

The smallest compiler-side change is a **resident-only full-VMEM address
contract**: admit pinned external slots across `0..1 MiB`, reserve disjoint
private spill and PACK scratch spans (for example from the 28,672-byte tail
when the chosen group fits), and verify every emitted load/store span against
that contract. Keep the existing bank-2 policy for ordinary virtual/DMA
programs. The compiler must also accept noncontiguous pinned output tiles
across repeated group images and preserve the output region during every
weight-phase launch. That change needs its own exact full-memory model proof;
the present result does not establish the full compiled gate.
