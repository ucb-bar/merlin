# Coherent pretrained expert M32, two N32 down tiles

This is an offline, compiler-generated **connected** gate/up K720 → BF16 VPU
SiLU×up → ordered down K2048 proof for the first 32 rows and first 64 output
channels of SmolVLA expert layer 0. It runs 64 producer programs followed by
two complete-K down programs. All numerical values stay in Atlas VMEM across
program changes. The host stages the BF16 source input initially and later
uploads only immutable FP8 weights and program images while the model core is
halted and drained. No physical upload transport or board execution is claimed.

The coherent M50 source capture is
`model2mlir/workloads/smolvla/fixtures/expert_full_activation/tile.npz`, SHA256
`824b4770d1bd70943560c95a50509090f728b5a088c3bbf4af38b07989894047`.
It was captured from the same full checkpoint as the gate/up and down FP8
weight fixtures. **Its first 32 activation rows differ in 13,841 BF16 words
from the earlier M32 capture.** The previous M32 expected output must not be
mixed with this source. The checkpoint has no expert MLP projection bias keys.

`abi.json` binds every generated virtual source SHA. The reproducible source
generator is `generate_expert_full_layer_phases.py`; `profile_expert_full_layer_phases.py`
checks all compiled images and executes two seeds in pinned `npu_model` RTL
numerics. The committed N1 source, one-flag Merlin compile receipt, machine
IR, and binary are a reviewable representative of the registered compiler
path. The full model receipt is
`../../evidence/smolvla-expert-full-m0n2-model-v1.json`.
`phase-manifest.json` records all 66 ordered immutable upload ranges and
hashes. Its `--compile-all` check recompiled every image with Merlin's single
`--atlas-bringup-no-dram` flag and matched every model-receipt program SHA.

The full M50 layout reserves product tiles at bytes 642,048–773,120, output
tiles at 786,432–880,640, and the second M block's raw BF16 input at
880,640–927,744. The full-resident external limit is byte 1,019,904, with
the remaining tail reserved for compiler spills. This bounded run writes only
the first two output tiles. Every byte of the 1 MiB VMEM was checked after
each upload and each program in both seeded runs. All images are ≤6,176 B,
under the 65,536 B IMEM cap, and contain zero DMA operations.

The bounded result took 485,542 device cycles excluding uploads and program
replacement, with 98,566,144 useful MACs (203.00 MAC/device cycle), MXU0 busy
83.79%, VPU busy 91.15%, and MXU1 idle. Immutable weight writes after initial
staging total 3,098,624 B; 66 program images total 305,948 B. The physical
upload time is unqualified, so these are compute-only utilization numbers.
