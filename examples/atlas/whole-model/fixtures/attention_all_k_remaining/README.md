# Source-derived K producers for keys 64–162

This is a bounded offline compiler and model proof for head-0 K blocks 2–5
of the first pretrained SmolVLA attention flow. The [source capture](source_receipt.json)
hooks both layer-0 K projections in the same checkpoint execution and checks
their source RoPE outputs against all 163 K rows in the pinned full-head
fixture. It reproduces the previously qualified K0/K1 BF16 activation, FP8
weight, and trigonometric bytes exactly. The capture stack is pinned in the
source receipt. TorchAO's MXU0-capped natural scales are E8M0 **121/121**
for the prefix K960 projection and **122/116** for the expert K720 projection;
the K output packs at code 121.

`build_k_projection_remaining_virtual.py` emits four source-derived resident
Atlas virtual programs and runs the registered 19-pass `--atlas-compile`
pipeline. K2 covers prefix keys64–95. K3 contains prefix keys96–112 and
expert keys113–127, so it computes two separate projection branches with
disjoint padded rows, combines their BF16 pre-RoPE tiles on the VPU, then
applies RoPE and packs on chip. K4 covers expert keys128–159. K5 covers
expert keys160–162 and pads the remaining lanes with zero. All four write
directly into the unchanged full-key attention kernel's K2–K5 slots.
`atlas.resident_full_vmem` places pinned operands below byte `0xF9000` and
private scratch in `0xF9000..0x100000`; the 2 KiB compiler PACK area remains
private. No numerical K value returns to the host.

| Block | Source rows | Program bytes | Modeled cycles | MXU0 busy | VPU busy |
| --- | --- | ---: | ---: | ---: | ---: |
| K2 | Prefix 64–95 | 6,396 | 9,834 | 81.33% | 89.18% |
| K3 | Prefix 96–112 + expert 113–127 | 11,160 | 16,882 | 83.47% | 90.52% |
| K4 | Expert 128–159 | 5,004 | 7,916 | 77.87% | 87.27% |
| K5 | Expert 160–162 | 5,004 | 7,916 | 77.87% | 87.27% |

The [model receipt](model_receipt.json) pins the source, virtual and emitted
program hashes, compiler binaries, selected RTL, two independent model seeds,
and exact per-image cycle and instruction counters. The four images execute
sequentially on **one** pinned `npu_model` Core. An independent ordered BF16
MXU0, BF16 RoPE, and FP8 pack oracle matches the K output bytes. After each
program, all 1,046,528 VMEM bytes outside the compiler-private PACK area
match the independently constructed expected state; the complete 1 MiB VMEM
hash is identical across both seeded runs. Source FP32 max absolute output
drift is 0.23339/0.25073/0.16246/0.10109 by block. Each image is below
the bringup 64 KiB IMEM limit and contains zero DMA instructions.

The one-flag Merlin bringup adapter separately recompiled all four source
files with bound [per-block receipts](k3.source_receipt.json). Every program
SHA matches the model image, including K3's `7d732bb6…e3e2f`. This proves
compatibility with the pinned no-DRAM target mode. The next check is one
same-Core chain with the earlier V, Q, K0 and K1 producers followed by the
full-key attention image. This receipt qualifies K2–K5 together; it does not
claim that later chain or physical execution. No board was used.

To reproduce, use `capture_k_projection_all_keys.py` with the pinned full
checkpoint and full-head fixture, then `build_k_projection_remaining_virtual.py`
for blocks 2–5. Run `profile_k_projection_remaining.py` with the fixture,
virtual sources, selected Atlas tools and pinned `npu_model`. Use a fresh
output path in the task's `.tmp/`; the profiler checks all source arrays,
regenerates each virtual source, recompiles and checks each image before
model execution.
