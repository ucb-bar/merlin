# Pretrained gate tile reuse sweep

`generate_gate32_reuse_stream.py` emits 2, 4, or 8 repetitions of the same
pretrained 32×32×32 expert gate panel. One captured FP8 activation and one
immutable TorchAO FP8 weight tile are staged in VMEM at `0x1000` and `0x1400`.
The weight is pushed once; each MXU0 matmul gets a fresh accumulator and its
BF16 result is scaled on the VPU by the fixture's exact 2^-16 exponent
restoration. Every panel gets its own 2 KiB output, starting at `0x1800`.
All numerical work remains on Atlas. The image uses no DMA or DRAM.

The `interleaved` schedule starts the second MXU0 matmul of each pair before
the VPU scales the first result. The `serial` schedule performs the same work
and stores the same outputs without MXU0/VPU overlap. The profiled timing is
96 cycles after a matmul, 32 after a pop, 64 after a VPU multiply, and 32
after each 256-byte store. Those waits passed the pinned model with exact
outputs and no path or bank conflicts. A 16-cycle store wait was rejected by
the model's busy VSTORE path; a 16-cycle pop wait hit an MRF bank conflict.
Shorter VPU waits did not preserve the intended serial/interleaved comparison.
These observations qualify this selected model schedule, not a silicon timing
minimum.

| Panels | Schedule | Model cycles | MXU0 busy | VPU busy | Concurrent busy | Image | VMEM window |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | serial | 877 | 289 (33.0%) | 197 (22.5%) | 0 | 176 B | 6,144 B |
| 2 | interleaved | 814 | 289 (35.5%) | 197 (24.2%) | 66 | 176 B | 6,144 B |
| 4 | serial | 1,413 | 545 (38.6%) | 329 (23.3%) | 0 | 272 B | 10,240 B |
| 4 | interleaved | 1,287 | 545 (42.3%) | 329 (25.6%) | 132 | 272 B | 10,240 B |
| 8 | serial | 2,485 | 1,057 (42.5%) | 593 (23.9%) | 0 | 464 B | 18,432 B |
| 8 | interleaved | 2,233 | 1,057 (47.3%) | 593 (26.6%) | 264 | 464 B | 18,432 B |

Busy fractions use **unit busy cycles divided by the complete modeled device
interval**, including setup, stores, and counter publication. Unit busy cycles
can overlap. Interleaving saves 63, 126, and 252 cycles for 2, 4, and 8
panels respectively, or 10.1% at eight panels. The 8-panel image has 107
retired instructions in the model's CSR bracket (2,225 sampled cycles).

The [receipt](evidence/smolvla-gate32-reuse-sweep-model-v1.json) binds the
pretrained fixture, generated source and image SHA-256 for every case, the
pinned `npu_model` Git tree, two identical model repetitions, exact output,
unchanged input and guard bytes, and zero DMA. The checked 8-panel
[interleaved source](gate32_reuse_8_interleaved.mlir) is committed as a concrete
candidate; its SHA-256 is
`d61282b4e84e354520353e466ababeac291f92eab0a2414bd33dbfcf9581fca8`.

To reproduce, run `profile_gate32_reuse_stream.py` with the pinned gate32
`panel.npz` and `receipt.json`, matching `atlas-source`/`atlas-bin`, the pinned
`npu_model` source and Git directory, and a fresh `--out-dir`, plus
`--store-delay 32 --matrix-wait 96 --pop-wait 32 --vpu-wait 64`.

This is a **model-only reuse ablation**, not a board run or a complete gate
projection. Repeating one captured panel raises steady-state unit occupancy
without representing distinct SmolVLA inputs or weights. The source activation
is already FP8, so it does not exercise runtime BF16-to-FP8 packing. The
separate one-panel board test qualifies that conversion. No simultaneous
MXU0/MXU1 execution is claimed here.
