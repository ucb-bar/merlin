# Pretrained SmolVLA expert complete-K down output tile

This offline result computes one **M32×N32×K2048** down projection output
tile through the connected layer-0 expert path. Sixty-four distinct
pretrained gate and up output-channel tiles each run their complete K720
projection, BF16 VPU scaling, and on-device
`0.5*gate*(1+tanh(gate/2))*up`. Each resulting 32×32 BF16 product tile
stays in a separate Atlas VMEM slot. A final compiler-generated program
restores those 64 tiles, packs them to E4M3 at E8M0 code 122, performs
MXU0 reset plus 63 **ordered** accumulates with the source-derived down
FP8 weights at E8M0 code 116, and applies the BF16 VPU scale. No host
numerical intermediate feeds any later phase. This is a complete-K
**output tile**, not the entire 50×720 expert output or full SmolVLA model.

The full gate/up weight [fixture](fixtures/expert_full_gate_up_fp8.npz) is
from pinned `lerobot/smolvla_base@c83c3163b8ca9b7e67c509fffd9121e66cb96205`.
Its [receipt](fixtures/expert_full_gate_up_fp8.json) records the checkpoint
byte ranges and source/packed hashes. The first two gate and up tiles
reproduce earlier source-captured TorchAO fixtures byte for byte. The
local checkpoint cache link was broken, so the required BF16 weight
ranges were fetched by HTTP. The full checkpoint file was not rehashed
locally; its pinned revision, linked ETag, and first-tile cross-checks
are the provenance boundary. The shared original BF16 activation and
complete down weight panels come from the earlier source fixtures.

`generate_expert_mlp_phases.py --tiles 64` emits 64 resident virtual
producer graphs and one resident virtual down graph. Every graph compiled
through the registered Atlas-MLIR `--atlas-compile` pipeline at clean
revision `f367521fbd453377510240633efd30fd20d3f2a9`. All 65 compiled
streams passed machine, timing, and generated-schedule verification.
The independent Merlin `--atlas-bringup-no-dram` CLI produced the same
6,176-byte down reducer binary SHA256
`b85be55926c531fbee6ab38b70d5f3c3c7e530120829fba4a8e94336cbc3d454`.
The [ABI](programs/expert_phase_k2048/abi.json) binds every generated
virtual source hash; the [model receipt](evidence/smolvla-expert-phase-k2048-model-v1.json)
binds all 65 compiled source hashes, binary hashes, counters, and VMEM
digests. Representative first/last producer and full reducer virtual,
machine, and binary artifacts are committed under `programs/expert_phase_k2048/`.
The generator and pinned fixture reproduce the other 62 producers.

The 64 BF16 product slots occupy VMEM bytes **642,048–773,119**. The
compiler's resident spill frame ends at byte 786,432, within the
conservative 1 MiB VMEM budget. Once all products exist, the host writes
65,536 bytes of immutable down FP8 weights into the now-dead original
activation/gate-weight slots at bytes 540,672–606,207. Between producer
programs, the host replaces only immutable gate/up weights while the
core is halted and drained. The selected model keeps the **same Core and
VMEM** across every IMEM reload; it checks that each upload changed only
allowed immutable slots. It then compares **every byte of 1 MiB VMEM**
against an independent target oracle after each of the 65 programs.
Diagnostic reads are not used as numerical inputs to later programs.

Two pinned `npu_model` runs with different randomized register seeds
passed every upload and program check. The independent oracle applies
the selected RTL `fma_bits` in K order for all gate/up K720 tiles and
the down K2048 tile, plus selected BF16 VPU tanh/multiply and an
independently checked lane FP8 pack. Both runs produce physical BF16
output SHA256
`8cf788abd5036cc1e8cdb96334f7cf0c2695e91c3f8faa3401b3be7c4b14b273`.
There are zero DMA instructions, zero DMA busy cycles, and no DRAM use.

| Measure | Selected model result |
|---|---:|
| Producer images | 4,584–4,588 B each |
| Down reducer image / IMEM limit | 6,176 / 65,536 B |
| Producer cycles | 7,302 each |
| Down reducer cycles / retired instructions | 9,107 / 1,543 |
| Total device cycles | 476,435 |
| Useful final MACs / device cycle | 202.48 |
| Aggregate MXU0 / VPU busy duty | 83.63% / 91.08% |
| Host immutable weight uploads between phases | 3,033,088 B |

Device cycle and duty totals include all 65 program executions, but
exclude host weight upload and IMEM reload time. Engine busy includes
FP8 packing, weight movement, and readout; it is not a direct measure
of arithmetic-array occupancy. MXU1 is idle in this proof. Physical
USB/JTAG upload transport and board execution remain unqualified, so
end-to-end latency and board utilization have not been measured. Source
model quality across the complete 50×720 layer has not been assessed.

To reproduce, run the committed generator with `--tiles 64`, the full
gate/up fixture and receipt, and the existing `down_proj` fixture and
receipt. Compile every generated `.mlir` with `atlas-opt --atlas-compile`
to its `.compiled.mlir` sibling using the pinned Atlas compiler. Then
run `profile_expert_mlp_phases.py --tiles 64` with that phase directory,
the source fixtures, compiler paths, and a clean pinned `npu_model`
source tree. The profiler rejects any image above 64 KiB, DMA, source
hash drift, incomplete phase, or unexpected VMEM write.
