# Pretrained SmolVLA connected expert MLP K32 milestone

This offline result joins source-derived layer-0 gate and up projections to
SiLU and the **first K32 panel** of the down projection. The registered
Atlas-MLIR `--atlas-compile` pipeline lowers Merlin's resident virtual IR.
All numerical intermediates are produced on Atlas and stay in VMEM. The
output is a partial down sum, **not** a full MLP output: the other 63 down
panels and the other 63 gate/up output-channel tiles have not executed.
There are no board runs, DRAM accesses, or DMA instructions.

The pinned source checkpoint is
`lerobot/smolvla_base@c83c3163b8ca9b7e67c509fffd9121e66cb96205`.
`generate_expert_connected_k32.py` reads the gate, up, and down fixtures
and their content hashes. Gate and up share the exact source BF16 input.
Each projection executes 23 K32 panels for K720, with 16 zero-padded tail
lanes. The on-device path is BF16 input → E4M3 FP8 at E8M0 code 122 →
MXU0 ordered accumulation with source-derived E4M3 FP8 weights at E8M0
code 116 → BF16 VPU scale → `0.5*x*(1+tanh(x/2))*up` using the selected
BF16 tanh LUT → E4M3 pack → first down K32 MXU0 panel → BF16 scale.
Only immutable weights and the original BF16 input are staged by the host.

| Admission or model result | Value |
|---|---:|
| Staged VMEM bytes, including four output slots | 103,424 |
| Highest VMEM byte touched, exclusive | 644,096 (`0x9D400`) |
| VMEM budget | 1,048,576 |
| Program / IMEM budget | 4,708 / 65,536 bytes |
| Complete cycles / retired instructions | 7,633 / 1,176 |
| Useful MACs / complete cycle | 197.48 |
| MXU0 / VPU complete-interval busy duty | 81.57% / 89.66% |

The independent oracle performs all 720+720+32 ordered `fma_bits` steps
per output element, then selected RTL BF16 VPU scaling, tanh, arithmetic,
and lane packing. Two independently initialized pinned `npu_model` runs
match the gate, up, SiLU×up, and partial down physical BF16 bytes, plus
**every other byte** of 1 MiB VMEM. Both runs report identical C00/C01
deltas, zero DMA busy cycles, and the same output hash. The MXU0 busy count
includes pack relayout and weight/readout commands; the useful MAC rate
counts only matrix multiplications. Engine busy is not an arithmetic
occupancy measurement.

Selected model output hashes (physical BF16 pair-halves):

| Output | SHA256 |
|---|---|
| Gate | `214a6d94fa68972b22309ae53d99745e6072509a962310ad748a155c39ecf8cf` |
| Up | `27cb76e8ee5a299a51e8a7f248001063648cbccc7cc71ee9b381c5cc373b4c51` |
| SiLU×up | `ebf948cb60a083dccc4c2577317a0633215f961ae5f097e5a8f42d6a677f23a8` |
| Partial down | `dd095713a5a9f2b0bd365ac61ac5cc02d9fb57f7779cd97475e0a3b945ae1f8c` |

The quantized gate and up outputs have mean absolute drift 0.02013 and
0.01941 versus source float32, respectively. Connected SiLU×up differs
from source BF16 down input by mean 0.005221, maximum 0.066406. Partial
down differs from a separately quantized first-panel computation using
the source down input by mean 0.000754, maximum 0.005127. These are
quality observations for this tile, not whole-layer quality guarantees.

The generator, virtual IR, compiled machine IR, 4,708-byte binary, VMEM
ABI, generic Merlin CLI receipt, and pinned full-memory model receipt are
committed beside this document. The virtual graph uses
`atlas.resident_vmem` with explicit pinned input/output slots and passes
the registered compiler at Atlas-MLIR revision
`098b1571fea70ff508b19475c380c917acdc899e`. The generic Merlin
front door independently emitted the same program SHA256
`98183f58d1639264a3a80d0840e944fb7931e0def13c3921ccbdcea0bbae084e`:

```sh
PYTHONPATH=src python -m merlin.compile_cli \
  --atlas-bringup-no-dram --workload smolvla-expert-connected-k32 \
  --bringup-virtual-ir examples/atlas/whole-model/expert_connected_k32_virtual.mlir \
  --bringup-source-receipt examples/atlas/whole-model/evidence/smolvla-expert-connected-k32-virtual-abi-v1.json \
  --bringup-compiler-source /scratch/agustin/merlin/tasks/atlas-attention-vmem/atlas-mlir \
  --bringup-compiler-bin /scratch/agustin/merlin/tasks/atlas-attention-vmem/.tmp/atlas-build/bin \
  --output ../.tmp/expert-connected-k32-generic-cli --run none --json
```

The CLI compiles and checks target admission; the separate model receipt
qualifies execution. Full K2048 down needs 64 connected gate/up channel
tiles and accumulation of all 64 down panels. Complete gate and up FP8
weights together are 2,949,120 bytes, beyond 1 MiB VMEM. Future phases
must stage immutable weights temporally, with explicit upload boundaries
and guards, while retaining numerical intermediates on Atlas.
