# Pretrained expert MLP K128 resident compiler milestone

The `capture_expert_full_weights.py` fixture contains all 64 pretrained
SmolVLA layer-0 gate and up FP8 weight channel tiles, quantized with the
same Atlas TorchAO BF16-first E4M3 transform at E8M0 code 116. Both
2,949,120-byte BF16 source tensor ranges came from the pinned
`lerobot/smolvla_base@c83c3163b8ca9b7e67c509fffd9121e66cb96205`
safetensors object. Its local cache link was broken, so the capture uses
HTTP byte ranges. The pinned revision and linked ETag identify the file;
the full 906 MB checkpoint was not rehashed locally. The full gate
fixture's first two tiles and full up fixture's first two tiles repack
byte for byte to earlier independently captured TorchAO fixtures. All
FP8 bytes lie in the selected MXU0 finite-normal domain. The compact
fixture and receipt pin the ranges and every source/packed-byte hash.

`generate_expert_mlp_phases.py --tiles 4` emits four resident virtual
gate/up K720 programs and one ordered down K128 reducer. Each producer
uses the same BF16 source activation in VMEM, with immutable FP8 gate/up
weights replaced while halted; it computes gate, up, and SiLU×up on
Atlas. Each numerical SiLU×up tile occupies a distinct 2,048-byte VMEM
slot. After all four producers, host staging replaces now-dead source
activation bytes with four immutable down FP8 panels. The final program
restores only device-produced products, performs MXU0 reset plus three
accumulates in K order, and writes the scaled BF16 partial down output.
Every virtual source passes the registered Atlas-MLIR `--atlas-compile`
pipeline under the resident VMEM ABI. Merlin's generic
`--atlas-bringup-no-dram` CLI separately reproduced the exact reducer
binary SHA256 `4c30b5e3e78926031e140f996e6186c502fcfc234df5b711f567a0b07219f3fc`.

Two pinned `npu_model` runs with different randomized register seeds
passed. The independent oracle performs all ordered RTL BF16 `fma_bits`
updates for each of the four gate/up K720 tiles and the down K128 tile;
it applies the selected RTL BF16 VPU scale, tanh, and multiplies, plus
an independent lane FP8 pack. The model compares **every byte of 1 MiB
VMEM after each immutable upload and each program**. No numerical
intermediate feeds a later phase from the host. No DMA or DRAM operation
occurs, and all five images fit 64 KiB IMEM. The model output SHA256 is
`faddd229b0b20eca6e232a6f063c176952095db8960f8a2a689cd29334824405`.

| Phase | Program | Model cycles | Immutable upload |
|---|---:|---:|---:|
| Four distinct gate/up producers | 4,588 B each | 7,302 each | 47,104 B between producers |
| Ordered down K128 | 460 B | 887 | 4,096 B |

The five programs take 30,095 device cycles, excluding weight upload
and IMEM reload time. Useful final work is 200.34 MACs per device
cycle; aggregate MXU0/VPU busy duties are 82.85%/90.52%. The highest
VMEM byte touched is 650,240 exclusive, below the compiler's fixed
786,432-byte resident spill-frame end and the 1 MiB chip limit.
The exact virtual/machine programs, ABI, model receipt, and generic CLI
receipt are committed beside this document.

This is an M32/N32/K128 partial down output. The same generator admits
64 product slots through byte 773,120, but the full K2048 schedule needs
its own exact compiler/model run. Physical upload transport and board
execution remain unqualified.
