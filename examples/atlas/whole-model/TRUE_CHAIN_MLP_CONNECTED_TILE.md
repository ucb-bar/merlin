# Connected true-chain SmolVLA expert MLP: first complete down tile

This is a **diagnostic connected source tile**, not a complete expert layer
or full action chunk. The input was captured at expert layer 0 during the
first flow step after all 302 selected TorchAO Linear transformations and
the quantized prefix. The capture binds checkpoint
`lerobot/smolvla_base@c83c3163`, quantization ID
`d7d39a3e531496b9fcc3c94bf52dad952854ec839e6a152756e1e2335b597ce6`,
and the true-chain gate fixture. Gate, up, and down all use Atlas E8M0
activation/weight codes `[121,115]`; this is distinct from the older
174-phase `[*,116]` diagnostic. The full gate/up/down packed pretrained
weights and TorchAO gate/up/SiLU×up/down reference tensors are in
`fixtures/quantized_chain_mlp_layer0/mlp.npz`, source SHA256
`d567373e2c787915b556a39f13d045c465af795579c7f76a56c047bada956a3f`.

Merlin generated 64 gate→SiLU×up producer phases covering all 2,048 hidden
channels for M32 source rows. Each producer writes its BF16 numerical
product into resident VMEM. One K2048 down phase reads all 64 products and
produces the first N32 output channels. Between halted, drained phases the
host changes only program and immutable FP8 weight bytes; no numerical
intermediate returns to the host. Every phase compiled via
`--atlas-bringup-no-dram --bringup-profile-kernel-cycles` and the selected
full Atlas-MLIR pipeline. The largest image is 6,196 bytes, the VMEM plan is
within 1 MiB, and no image has a DMA instruction.

Two pinned RTL-numeric `npu_model` replays with initialization seeds 317
and 719 matched an independent ordered MXU0 BF16-FMA/VPU oracle after
**every** phase, including all 1 MiB of VMEM after each immutable upload
and each program. The final M32×N32 down output SHA256 is
`9f1054517ff6874203ee6d34bb42fcf6984b9d32e77aa755457bb2653ce53fc1`.
Compared with the TorchAO quantized-chain eager FP32 down output, the Atlas
BF16 result has MAE 0.008668 and maximum absolute error 0.043849.

| Pinned model measure | Result |
| --- | ---: |
| Sum of 65 DBG1/C11 target intervals, excluding uploads | 476,370 cycles |
| Sum of complete program intervals through drained ECALL | 476,825 cycles |
| Source-useful gate/up/down MACs for this output tile | 96,468,992 |
| Structural nominal MXU0 useful peak fraction over program intervals | 19.776% |
| MXU0 / VPU all-operation busy duty over program intervals | 83.56% / 91.00% |
| Immutable weight uploads between phases | 3,033,088 bytes |
| Initial BF16 activation and first gate/up weight staging | 94,208 bytes |

The peak basis is `structural_nominal` at 1,024 MXU0 MAC/cycle. MXU and VPU
busy duty include broader execution-unit service, not source-useful
throughput. The model does not time the 3,127,296 total host upload bytes;
the physical UART/JTAG transport cost must be measured separately. This
phase sum also cannot be inserted into a continuous single-ROI comparison
without accounting for halted boundaries and immutable uploads. FireSim
DDR3 is a different memory path.

The current producer schedule packs the same activation tile for every
gate/up projection and hidden-channel tile: 3,014,656 issued producer pack
elements, including K padding, from only 23,040 unique source activation
elements. This repeated VPU/VMEM work is a concrete compiler target for a
device-resident cross-phase FP8 activation cache. It explains why high
all-operation VPU busy duty does not establish high useful MLP throughput.
The first complete output tile passes; M50 tail rows and N32–N719 down
output tiles remain to be qualified before calling the layer complete.

Reproduction sources and hash-bound phase binaries are under
`fixtures/quantized_chain_mlp_layer0/{phase_sources,phase_compiled}`;
`m0n0_model_receipt.json` records per-phase program, input-state, output,
cycle, instruction, upload, and busy hashes/counters. The ordered-FMA native
oracle binary is included for same-machine reproduction and was
differential-checked against the pinned Python RTL implementation.
