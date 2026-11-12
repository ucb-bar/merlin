# Pretrained SmolVLA gate: full-layer reference

This is an **offline, hand-scheduled machine-stream reference**, not a Merlin
native binding or an `--atlas-compile` result. It fixes the source tensors,
phase layout, exact device oracle, and expected model behavior for a future
semantic-to-virtual compiler path. No physical board ran.

## Source and numerical contract

`fixtures/gate_full_m50n2048/tile.npz` captures the real
`vlm_with_expert.lm_expert.layers.0.mlp.gate_proj` from
`lerobot/smolvla_base@c83c3163b8ca9b7e67c509fffd9121e66cb96205`.
The pinned safetensors SHA-256 is
`7cd549ac2351fb069c0ddb3c34ad2d09cfc92b56a15dccdfc2e41467aaca01eb`.
M=50, N=2048, K=720, and this gate has no bias. TorchAO's Atlas E8M0
wrapper uses activation code 122 and weight code 116. The fixture contains
every distinct weight and activation panel, BF16 source values, packed FP8
values, and the source FP32 output. The last K panel has 16 zero columns.
The second M block has 18 valid rows and 14 zero rows. Its fixture SHA-256 is
`cf5c9d8dc2a265ace5704213b70304761de7f3f13106aa86fef87bd057bb58f5`.

`generate_gate_full_phase.py` emits three physical machine programs with
N=896/896/256. `profile_gate_full_phases.py` verifies them against independent
MXU0 and MXU1 integer oracles, checks every byte of the staged VMEM window
including guards after each phase, and repeats the entire three-launch run
twice. The two samples agree exactly. The receipt is
`evidence/smolvla-gate-full-hand-scheduled-model-v1.json`; it binds source
and emitted image hashes, pinned model source, counts, counters, and output.

## VMEM and launch contract

| Region | Byte addresses | Size |
| --- | ---: | ---: |
| Reserved prefix | `0x00000..0x01000` | 4,096 B |
| M64 BF16 input | `0x01000..0x18000` | 94,208 B |
| Immutable FP8 weight bank | `0x18000..0xB9000` | 659,456 B |
| M64 tile-major BF16 output | `0xB9000..0xF9000` | 262,144 B |
| Trailing capacity | `0xF9000..0x100000` | 28,672 B |

The checked guard extends four bytes after the output, leaving 28,668 B.
At initial staging, the host writes BF16 input once, fills output with the
checked sentinel, and installs phase 0's immutable weights. Between launches,
only the weight bank changes. Output and input stay resident. The three
weight uploads are 659,456, 659,456, and 188,416 B. No numerical intermediate
is transferred to the host, and no DMA or DRAM instruction executes. Final
output is read once after phase 2. This is a model contract, not a board
upload-time measurement.

## Hand-scheduled model result

The three images use 39,060, 39,060, and 11,188 B of the 64 KiB IMEM limit.
Device cycles are 98,554 + 98,554 + 28,166 = **225,274**; summed cycle CSR
delta is 225,250 and instruction CSR delta is 22,300. Across the full device
interval, MXU0, MXU1, and VPU engine-busy cycles are 126,496 (56.15%),
77,920 (34.59%), and 57,219 (25.40%); the MXUs overlap for 65,504 cycles.
The 73,728,000 valid MACs yield 327.28 useful MACs per device cycle. Busy
counts include in-flight weight and readout commands, so they are engine duty,
not pure array compute occupancy.

The exact quantized output differs from source FP32 by mean/max absolute
0.01891194/0.21241784. Against the TorchAO FP8-format-only FP32 contraction,
mean/max absolute error is 0.00765931/0.17450476. These are quality
comparisons, not host-side execution intermediates. The device-only latency
is `225274/core_hz` seconds. Including immutable weight upload is
`225274/core_hz + 1507328/upload_bytes_per_second` seconds; neither rate was
measured on hardware.

## Compiler boundary still needed

Atlas-MLIR's registered `--atlas-compile` consumes virtual SSA functions and
currently inserts DRAM boundary DMA for `virtual_input_*` and
`virtual_output_bf16`. The hand-generated physical streams here only passed
machine verification and timing checks. To compile this request through the
intended pipeline, virtual boundaries need explicit VMEM-resident addresses,
including packed 1,024-byte FP8 weight tile stride, 2,048-byte BF16 input and
output tile stride, and phase-specific first output index. The virtual pack
must retain the source BF16-to-FP8 E8M0 code 122 and the final BF16 scale
factor 2^-16. The compiler must preserve 23-panel accumulation per tile,
MXU0/MXU1-specific numerical behavior, and independent live accumulator
handles. A successful compiler result must repeat the exact two-run/guard
verification above before replacing this reference.
