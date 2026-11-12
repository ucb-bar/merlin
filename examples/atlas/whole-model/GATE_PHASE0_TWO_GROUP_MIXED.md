# Two resident gate groups on both MXUs

This offline comparison uses phase 0 of the pretrained SmolVLA gate. It
executes groups 0 and 1, covering four distinct N32 output tiles, both M32
blocks, all 50 valid rows, and all 23 K32 panels. The same 659,456-byte
immutable N896 FP8 weight bank and 94,208-byte BF16 activation input are
staged once before the first launch. Both groups write to the stable global
output region `0xB9000..0xF9000`; the second launch retains the first
launch's outputs on the **same `npu_model` Core**. The host reloads IMEM
between halted launches and writes no VMEM bytes between them. Upload latency
is unmeasured; all cycle numbers below are compute only. No DRAM or DMA is
used, and no physical board ran.

`emit_gate_full_phase_virtual.py --mixed-units` builds a checked Merlin
semantic request for each group and emits Atlas virtual IR with
`atlas.resident_vmem` and `atlas.resident_full_vmem`. Local N tile 0 is
assigned to MXU0's ordered BF16 FMA arithmetic; local N tile 1 is assigned
to MXU1's anchored IPT cap448 arithmetic. The registered `--atlas-compile`
pipeline generated the [two mixed images](fixtures/gate_phase0_two_group_mixed).
The all-MXU0 images use the same source capture, slots, selected RTL and
compiler executable SHA. All four images are below Merlin's 64 KiB program
cap; the largest is 5,764 bytes. The emitted binaries contain 92 MXU0
matmuls per all-MXU0 group or 46 MXU0 and 46 MXU1 matmuls per mixed group.

The [same-Core model receipt](fixtures/gate_phase0_two_group_mixed/model_receipt.json)
pins `npu_model` revision
`74982e7c68bd28ba6505b4df37290f198102ccce`, RTL
`0079c0541111197741a231c002e3843fa6f545b2`, and compiler tool SHA-256
`6be8e4adf6ca0c7b8c9fedffd09ba96f6cf18defad773b3a8d4560767af1c294`.
Both complete runs per variant matched all eight relevant output tiles
against independent unit-specific target oracles. After **each** launch,
1,046,528 VMEM bytes outside the reserved 2 KiB PACK scratch matched the
expected state, including prior outputs, current outputs, immutable inputs,
the remainder of the output region, and guards.

| Two launches, full interval | All MXU0 | Mixed MXU0 + MXU1 |
| --- | ---: | ---: |
| Compute cycles | 22,832 | 20,060 |
| Retired instructions | 2,880 | 2,844 |
| Valid source MACs/cycle | 201.82 | **229.71** |
| MXU0 busy | 78.57% | 75.23% |
| MXU1 busy | 13.49% | 31.84% |
| VPU busy | 55.90% | 63.63% |
| MXU0/MXU1 concurrent busy cycles | 1,188 | 3,526 |

Mixed units improve complete-interval useful MAC throughput by **13.8%**.
Engine busy includes weight pushes and pops, so it is not pure systolic MAC
duty. In the all-MXU0 program, MXU1's 13.49% busy is compiler PACK relayout,
not useful gate matmul. The mixed arithmetic policy changes numerical
outputs: mean/max absolute error versus source FP32 is 0.01886343/0.18847990
for mixed and 0.02146089/0.21241784 for all MXU0. Each output is checked
against its assigned unit's exact oracle, not against the other unit.

The source emitter's phase/group layout is parameterized across all 32 N64
subgroups: local even/odd N tiles can use MXU0/MXU1 while external slot
addresses, immutable weight upload phases N896/N896/N256, and persistent
output addresses remain unchanged. A complete mixed full-gate result still
requires compiling the remaining 30 images and a two-run, 32-launch
same-Core model replay with unit-specific oracles. This two-group receipt
does not establish that larger run.
