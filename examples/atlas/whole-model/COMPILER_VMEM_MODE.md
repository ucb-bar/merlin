# Merlin and Atlas-MLIR VMEM-only compiler path

The original gate, patch, and attention model programs in this task are
hand-scheduled Atlas **machine** IR. Their exact outputs, quantization
oracles, VMEM layouts, and counters are useful references. The one-site
TorchAO gate32 bridge binds a selected Merlin request to a machine template.
The new resident virtual path below is a distinct compiler result.

## Current compiler boundary

Atlas-MLIR's registered `--atlas-compile` pipeline expects `func.func`
containing `atlas.virtual_*` values. It runs MXU state spilling, virtual
verification, boundary conversion, virtual scheduling, spilling and register
allocation, machine lowering, machine scheduling, and timing verification.
The selected pipeline expands to 19 passes. It includes PACK relayout and
the lowerer's immutable-weight reuse; the optional guarded-PACK rewrite
requires a statically proven finite producer, which externally restored BF16
source panels do not provide. Enabling that optional rewrite on the K32 gate
source produced byte-identical compiled IR, so it has no missed conversion
for this case.
The existing `virtual_input_*`/`virtual_output_bf16` boundary remains
DRAM-based. The new `atlas.resident_vmem` function mode instead uses pinned,
typed `atlas.virtual_slot` input/output regions with `virtual_restore` and
`virtual_save`. The verifier rejects DRAM boundaries and DMA in that mode,
requires external input provenance, prevents input writes and output reads,
and checks slot overlap and the compiler spill frame. The compiled K32 gate
image is 164 bytes, zero DMA, and exact in two full-VMEM pinned model runs.

`--schedule-atlas-stream` can optimize an **untimed physical stream**, but
that is only the last machine scheduling stage. On a source-derived N64 K720
gate reference it reduced exact modeled runtime from 4,845 to 3,548 cycles
after removing hand delays. It does not supply virtual allocation, boundary
placement, or general graph lowering. It rejected the existing timed input
until delays were removed. A six-key attention scheduler candidate passed
machine and timing verification but failed to halt in the pinned model, so it
is not a qualified replacement.

## Required resident VMEM mode

The intended user entry point is one Merlin compile flag,
`--atlas-bringup-no-dram`. It selects the pinned Sophia Lake bringup target,
the selected RTL, a 1 MiB VMEM limit, a 64 KiB practical IMEM limit, and the
Atlas virtual `atlas.resident_vmem` mode together. The flag must reject
unsupported layouts or operations without falling back to a DRAM program.
The adapter passes `program-size-limit-bytes=65536` into the registered
compiler pipeline and checks the emitted binary as well. The selected Atlas
source configuration has 128 KiB physical IMEM, but the current bringup
admission uses the smaller 64 KiB bound from the hardware discussion. The
build receipt records this selection so the mode is reviewable.

With Merlin installed and `atlas-opt`/`atlas-emit` from the selected build on
`PATH`, a source-admitted workload needs only that target-mode switch:

```sh
python -m merlin.compile_cli --atlas-bringup-no-dram \
  --workload smolvla-gate32-k720 --output /path/to/fresh-output --json
```

For a cycle-measured board image, add `--bringup-profile-kernel-cycles`.
This optional flag asks the same registered Atlas pipeline to insert an
in-program `C00` interval and publish its 32-bit cycle delta to DBG1/C11.
It preserves the existing unprofiled image hashes. Clear C01 before launch,
wait for ECALL status 5, then read DBG1 and C01; C00 keeps counting while
Atlas is stopped, so JTAG reads around launch cannot isolate kernel cycles.
The [profiled K32 fixture](fixtures/gate_virtual_k32_profiled/README.md)
records exact full-VMEM model evidence and the compiler receipt. It has not
run on physical hardware yet.

The auto source cases are `smolvla-gate32-k32`, `smolvla-gate32-k720`,
`smolvla-gate-m50n64-k720`, `smolvla-gate-m50n128-k720`,
`smolvla-gate-m50n64-mixed-k720`, `smolvla-gate-m50n128-mixed-k720`,
`smolvla-gate-m50n128-group2-k720`,
`smolvla-gate-m50n128-mixed-group2-k720`, `smolvla-q-rope-prefix32`,
`smolvla-k-rope-prefix32`, `smolvla-k-rope-prefix-next32`,
`smolvla-v-prefix32-xlu`, `smolvla-patch-conv-k768-tile`, and
`smolvla-patch-conv-k768-raw-strip` (the two Conv cases require the sibling
pinned Model2MLIR source fixture). The [M50×N128 grouping ablation](GATE_N128_GROUPED_COMPILER.md)
compares one-program schedules from the same source fixture and quantization.
The Q case checks
its pinned pretrained fixture against the source capture receipt before
generating the complete K720 Q
projection and RoPE program. A fresh one-flag compile reproduced the
4,744-byte model-qualified Q image SHA-256 `97861623e57a8fa902b53071819fe748317032e6215ae527c5579b97b2e99625`
with zero DMA and the 64 KiB pipeline limit. The V case checks its pinned
K960 source fixture and emits the model-qualified XLU transpose variant;
a fresh one-flag compile reproduced its 3,156-byte image SHA-256
`35e226a9d41d978f77c75488c649b09ccb5569fe132d1a4a1ed1a56cbcff6d59`.
The K case similarly checks its pinned K960 source fixture and emits the
RoPE producer; a fresh one-flag compile reproduced its 6,148-byte image
SHA-256 `41d184437781d056e1684620e4b6f1a0783c4f82fcf592e6a791562813770de4`.
The second prefix K block uses the same mode and reproduced its 6,148-byte
qualified image SHA-256 `afd11e842fe4e37b6a22bc43a9a500d242a95a710dec272ef950201e5b971159`.
Other admitted
source graphs can use `--bringup-virtual-ir` and its matching
`--bringup-source-receipt` under the same mode flag. Compilation produces
`program.bin`, the optimized IR, and a receipt; model replay is a separate
qualification step.

The selected compiler mode must take a source-derived Merlin semantic graph,
emit Atlas virtual IR, and run the registered optimized `--atlas-compile`
pipeline. Its input and output values must live in checked, preinitialized or
writeable VMEM regions, with no DRAM access and no DMA instruction. The mode
must prove that pinned buffers, compiler scratch, spills, PACK relayout
scratch, and guards fit without aliasing inside the conservative 1 MiB VMEM
window. It must reject an unproved layout before emission. Immutable FP8
weights may be loaded between phases; no numerical intermediate may return
to the host.

The first executable compiler case is the pinned pretrained gate32 K32
TorchAO capture with explicit E8M0 codes and selected Atlas arithmetic. A
checked source tensor capture and gate-specific semantic request produce
Atlas virtual IR, which runs through `--atlas-compile` and `atlas-emit`.
The 164-byte image has zero DMA and exactly matches an independent target
oracle and full 1 MiB VMEM snapshot in two pinned `npu_model` runs: 475
cycles, 40 retired instructions. This is a bounded lowering, not yet a
general Model2MLIR source-graph converter.

The same single flag now auto-emits and compiles a distinct-panel K720 gate
tile: 2,336 bytes, 3,576 cycles, 583 instructions, zero DMA, exact two-run
full-memory model proof. MXU0/VPU engine duty is 85.49%/87.39%, while
useful work is 206.17 MAC/cycle. The checked gate-specific semantic mapping
is documented in [GATE_VIRTUAL_COMPILER.md](GATE_VIRTUAL_COMPILER.md).

The flag also auto-emits the pinned pretrained patch Conv2d K768 output
tile when the sibling Model2MLIR source fixture is present. Its Merlin
semantic request lowers 24 source panels, MXU0 accumulation, VPU scaling,
and bias through the registered pipeline. The 2,480-byte image passed two
exact full-VMEM model runs in 3,714 cycles, with MXU0/VPU duty
85.57%/91.25%. The BF16 im2col panels are captured inputs; device image
gathering is still open. Separately, a [compiler-generated K32 raw-input
path](patch32_resident_gather.md) copies one pinned source strip on device
before pack and MXU0. It matches full VMEM twice but takes 10,414 cycles,
mostly scalar gather; this particular source strip already has physical
panel byte order and does not qualify general im2col. See
[PATCH768_VIRTUAL_COMPILER.md](PATCH768_VIRTUAL_COMPILER.md) for the K768
contraction result.

The source-checked [raw-strip patch Conv variant](PATCH768_RAW_STRIP_COMPILER.md)
uses 24 byte-identical aliases of a staged BF16 `3×16×512` source strip for
the first 32 adjacent patches. Its one-flag 2,480-byte image has zero DMA,
reproduces the panel-staged output exactly, and passed two full-VMEM model
runs at 3,714 cycles. The initial FP32→BF16 cast and three-channel strip
compaction are host input staging; arbitrary im2col remains unqualified.

The same resident compiler ABI now qualifies the pretrained expert down
K2048 tile (6,404 bytes, 9,234 cycles, 1,600 instructions, MXU0/VPU busy
91.27%/92.90%, 227.11 useful MAC/cycle) and a source-observed gate/up
SiLU32 tile (156 bytes, 531 cycles, 38 instructions, VPU busy 86.25%).
Both are exact against independent target arithmetic and all 1 MiB VMEM
bytes in two pinned model runs. In these separate tile tests, the down
input and SiLU inputs are staged source values.

A later connected expert K32 image runs full K720 gate and up N32
projections, computes SiLU(gate)×up on Atlas, and uses that result for the
first K32 down panel. It verifies gate, up, SiLU and down outputs plus all
1 MiB VMEM bytes in two pinned model runs: 4,708-byte image, 7,633 cycles,
1,176 instructions, zero DMA, MXU0/VPU duty 81.57%/89.66%. The down result
is only a K32 partial sum of K2048; expanding to all 64 channel tiles
needs temporal immutable weight staging under the 1 MiB cap.
The [phased K64 continuation](EXPERT_MLP_CONNECTED_K64.md) has now
compiled two distinct K720 gate/up channel tiles and an ordered K64 down
reduction as three resident programs. One pinned model core preserves
device-produced SiLU×up tiles across halted program reloads; the host
changes only immutable FP8 weights. All intermediate and final VMEM bytes
match independent RTL arithmetic after every phase in two runs, with zero
DMA. The programs total 15,879 device cycles, excluding upload and reload
time. That K64 milestone preceded the complete-K tile below.
The [complete-K2048 output tile](EXPERT_MLP_PHASED_K2048.md) has since
passed the same protocol over 64 distinct gate/up K720 channel tiles and
one ordered down K2048 reducer. Its 65 compiler-generated programs passed
two pinned model runs that checked every VMEM byte after every upload and
program. Device execution totaled 476,435 cycles excluding 3,033,088 bytes
of immutable uploads and program reloads; MXU0/VPU duty was
83.63%/91.08%. It produces one M32×N32 output tile, not the complete
M50×N720 expert layer.

A source-derived masked attention K32 slice also compiles via the same
resident ABI: Q BF16 pack at E8M0-121, MXU0 QK, masked VPU softmax and
P pack at117, then MXU1 PV. Its 676-byte image takes 3,050 cycles and
1,904 instructions in two exact pinned full-memory runs, with zero DMA.
It covers only keys96:128 and one query block; K/V are staged FP8 values.
The newer first-query-block compiler program connects full K64 QK across
all 163 masked keys, one global softmax and first32 PV output columns.
The main compiler branch emits 1,892 bytes and exactly matches the frozen
20,480-byte P/PV target across two pinned full-memory model runs: 5,377
cycles, 472 instructions, zero DMA, VPU duty 88.71%. A second compiled
image reuses the six on-device
P tiles across **both** 32-column PV halves: 2,088 bytes, 6,306 cycles,
521 instructions, zero DMA, and exact 22,528-byte target/full-memory x2.
The same resident image has since passed a second invocation for
the 18 valid tail rows (14 finite dummy rows are discarded). The two
model-qualified invocations assemble exact P `[50,163]` and BF16 output
`[50,64]` for pretrained head 0 in 12,612 modeled compute cycles on the
main compiler branch. Q/K/V are still staged captured inputs; projection
and RoPE producers, the other heads, and enclosing layer remain open.
One [complete K960 V projection tile](v_projection_attention_connected.md)
now runs before the same full-key attention program on one model core. It
produces and transposes the first 32 prefix V rows/head-0 columns into the
attention VMEM input without a host numerical intermediate; both programs
passed independent target oracles and full-VMEM checks twice. Its scalar
FP8 transpose makes producer MXU0 duty only 14.75%. A later registered XLU
transpose reduced the V producer from 27,353 to 4,684 cycles with exact
output bytes, and the first Q/K projection and RoPE panels now feed the
same resident attention kernel; see
[connected K/Q/V attention](kqv_projection_attention_connected.md).
The second prefix K panel is also connected
[here](kqv_projection_attention_k1_connected.md). Other K/V panels and the
second query block still require source-coherent connection.

The original resident allocator keeps external slots in bank 2
`0x84000..0xbffff`. The opt-in Atlas virtual function attribute
`atlas.resident_full_vmem` now admits pinned external slots across
`0x01000..0xf9000`, reserves `0x00000..0x00800` for PACK scratch, and puts
compiler spills in `0xf9000..0x100000`. The Merlin bringup flag remains the
single target/config switch; a source emitter selects the full-VMEM address
contract when its checked layout needs it. One source-derived N64 gate
subgroup has compiled and passed two pinned full-memory model runs with the
entire N896 weight bank and persistent N2048 output region staged/guarded.
The [capacity plan](GATE_FULL_PHASE_COMPILER_CAPACITY.md) and
[subgroup proof](GATE_FULL_PHASE_COMPILER.md) record the exact bounds.
All 32 distinct subgroup images have since compiled and matched the full
M50×N2048 gate target and expected VMEM state after every launch in two
model runs: 365,312 compute cycles, 78.57% MXU0 duty, and 201.82 valid
MACs/cycle. That first multi-launch harness rehydrates VMEM into a fresh
model core for each image. A separate two-run replay now keeps one model
core across all 32 halted IMEM reloads, writes only immutable FP8 weights
at phase changes, and matches all outputs and VMEM guards after every
launch. It qualifies device-resident numerical continuity in the model.
The 1,507,328 bytes of immutable phase weight uploads and program reloads
are excluded from compute cycles.
A separate [mixed-MXU full gate](GATE_FULL_THREE_PHASE_MIXED_COMPILER.md)
ran the same 32 subgroup/three-phase sequence on one model core twice, with
unit-specific exact oracles and no host numerical intermediate. It reduced
compute-only time to 320,960 cycles, or 229.71 valid MACs/cycle, while
MXU0/MXU1/VPU engine busy was 75.23/31.84/63.63%. Physical upload and
IMEM reload time remain unmeasured. A source-correct 17,712-byte N128
capacity slice also compiled and matched its target outputs and all VMEM
outside the declared 6,144-byte private spill frame twice; spilling makes
it slower than the bounded N64 schedule.

The [full coherent expert M50×N720 layer](programs/expert_full_m50n720/README.md)
now passed two same-Core offline model runs across 174 registered compiler
images. All 36,000 natural down outputs and every 1 MiB VMEM state after
each upload/program matched independent ordered RTL arithmetic. Compute-only
time was 1,351,658 cycles; MXU0/VPU engine busy was 86.36/92.34%.
Its 8,996,864 bytes of immutable weight uploads and 871,016 bytes of IMEM
images have no qualified physical transport latency. The ordered manifest
regenerates the virtual source and can invoke the one-flag Merlin compiler
for every image; a bounded 66-image compile-all check matched image hashes.

The [all-K head-0 attention chain](KQV_ALL_K_CONNECTED.md) now connects
source-derived projection and RoPE for all 163 K rows in nine registered
images on one model core. Its first32 query rows and first32 V keys are
device-produced; other V keys remain staged. K/Q/V target arithmetic and
PV have independent exact oracles. Softmax BF16 probabilities have FP32
drift and FP8 pack checks but no independent bit-exact RTL oracle.

Next, qualify a downstream full-gate layout handoff, full174-image one-flag
compile parity, and connect the remaining attention V panels and second
query block.
The hand-scheduled reference results are comparison oracles for each step,
not substitutes for that compiler proof. No physical board run is part of
the current offline work.
