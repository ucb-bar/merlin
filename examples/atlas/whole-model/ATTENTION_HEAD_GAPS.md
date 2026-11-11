# Toward a resident SmolVLA expert attention head

## Registered virtual compiler milestone

`attention_k32_masked_virtual.mlir` is a source-derived `func.func` with
`atlas.resident_vmem`, pinned VMEM input/output slots, and virtual Q pack,
MXU0 QK, masked VPU softmax, P pack, and MXU1 PV operations. It compiles
through the registered 19-pass `--atlas-compile` pipeline. The emitted image
is 676 bytes and has no DMA or DRAM boundary. The BF16 Q input is staged in
the physical two-half tile layout; K and V are source-captured FP8 panels.
All numerical intermediates stay on Atlas. Saved P BF16, P FP8 and PV BF16
are diagnostic outputs.

This first compiler slice covers queries 0:32, keys 96:128, QK reduction
0:32 and value columns 0:32. Its true source prefix mask gives 18..32
enabled keys per row. Two pinned RTL-numerics core-model runs each took
3,050 cycles and 1,904 retired instructions; MXU0/MXU1/VPU busy cycles
were 130/70/928, or 4.26%/2.30%/30.43%. DMA was idle. Every masked
probability was zero. Independent target arithmetic checks matched the
saved BF16 probability-to-FP8 pack and BF16 PV scale exactly. Against the
independent quantized FP32 **partial** oracle, maximum absolute differences
were 0.00834 for probabilities and 0.00784 for PV. The pinned
`attention_k32_masked_virtual_receipt.json` and 5,120-byte target artifact
record source, compiler, image, RTL, model and output hashes. The source
capture is `attention_full_head0` from model2mlir commit `db31225`.

Recompiling the identical virtual source on the main task's newer Atlas
compiler produced a 404-byte image. Two independent pinned full-VMEM runs
matched the same frozen P FP8, P BF16 and PV BF16 targets exactly in 1,241
cycles and 100 retired instructions. MXU0/MXU1/VPU busy cycles were
200/70/997 (16.12%/5.64%/80.34% of the complete interval). The
[main-branch receipt](attention_k32_masked_virtual_optimized_receipt.json)
records its compiler and image hashes separately from the original
676-byte/3,050-cycle branch result. These are two compiled schedules for
one partial attention slice, not two different model shapes.

This compiled slice is not a full head: the second QK reduction block,
remaining 131 keys, final 18 query rows and second 32 output columns still
need connected virtual lowering. The current resident ABI admits external
slots only within `0x84000..0xBFFFF`; broader full-gate staging overlaps
fixed compiler PACK and spill scratch. A per-function placement plan with
external/scratch nonoverlap proof is needed before claiming a full-VMEM
resident layout.

`build_attention_fullkeys_virtual.py` generates
`attention_fullkeys_q0_virtual.mlir` from the full-head shape and resident
tile ABI. It connects two Q BF16→FP8 producers, all 12 K weight panels,
six true-mask score tiles, one global row maximum and row sum across all
163 valid keys, six P packs, six V panels and MXU1 PV accumulation. Its
first 32 queries use the complete 64-wide QK reduction and the true
163-key source mask; the final 29 lanes are padded and masked. It still
returns only the first 32 of 64 value columns.

Registered `--atlas-compile` emits a 3,020-byte, 18-matmul, zero-DMA
image. Two pinned model runs reproduced the complete 1 MiB VMEM image,
12,874 cycles and 7,698 retired instructions. MXU0/MXU1/VPU were busy
1,001/432/4,302 cycles (7.78%/3.36%/33.42%). P and PV bytes exactly
match the separately hand-generated, model-qualified first-query-block
reference, and independent target checks match P BF16→FP8 packing and PV
BF16 scaling. Every masked or padded P lane is zero. Maximum absolute
differences from the independent quantized FP32 full-key reference are
0.01256 for P and 0.00325 for PV. The 20,480-byte exact target and receipt
are `attention_fullkeys_q0_virtual_target.bin` and
`attention_fullkeys_q0_virtual_receipt.json`. This is a compiled first
query/output block, not a complete 50-query, 64-output-column head.

The main task's newer Atlas compiler emitted 1,892 bytes from the identical
virtual source. Its two pinned full-memory runs matched the same frozen
20,480-byte P/PV target and hand reference exactly in 5,377 cycles and
472 retired instructions. MXU0/MXU1/VPU were busy 1,274/432/4,770 cycles
(23.69%/8.03%/88.71% of the complete interval). All masked and padded P
lanes remained zero; independent P pack and PV scale checks passed. The
[optimized receipt](attention_fullkeys_q0_virtual_optimized_receipt.json)
records this compiler/image separately from the 3,020-byte branch image.

`build_attention_fullkeys_n64_virtual.py` reuses those six device-resident
P tiles for **both** 32-column PV blocks. Its generated
`attention_fullkeys_q0_n64_virtual.mlir` covers all 64 value columns for
the first 32 queries. Registered compilation emits a 3,228-byte,
24-matmul, zero-DMA image. Two pinned model runs each took 13,553 cycles
and 7,750 retired instructions; MXU0/MXU1/VPU busy fractions were
7.39%/6.26%/32.23%. The first PV half and all P bytes match the earlier
independent hand stream exactly. The second PV half passes an independent
BF16 target-scale check. Relative to the independent quantized FP32
full-64-column reference, maximum absolute output difference is 0.00401.
`attention_fullkeys_q0_n64_virtual_receipt.json` and its exact target
artifact pin both outputs. This remains a first-query-block result: query
rows 32:49 are unexecuted, and the resident input Q/K/V panels are staged
fixtures rather than connected projection outputs.

The main task's newer compiler lowered the identical full-value-width
virtual source to 2,088 bytes. Two pinned full-memory runs matched the same
22,528-byte target exactly in 6,306 cycles and 521 retired instructions,
with zero DMA. MXU0/MXU1/VPU busy cycles were 1,274/849/4,836
(20.20%/13.46%/76.69% of the interval). The
[optimized N64 receipt](attention_fullkeys_q0_n64_virtual_optimized_receipt.json)
pins this schedule separately from the earlier 3,228-byte/13,553-cycle
branch result. Both P and PV halves are device-produced. The remaining
18 query rows are qualified by the second invocation below; connecting
projection-derived Q/K/V remains open.

The same compiled N64 image also processes source query rows 32:49 as a
second 32-row invocation. The final 14 lanes have zero Q and a finite
dummy softmax over the 163 real keys; their outputs are discarded. The
18 real rows use their exact source prefix masks, and all masked/padded
probabilities are zero. Two pinned model runs for the second invocation
match complete 1 MiB VMEM and a frozen exact target. An independent
integer MXU1 anchored-dot oracle checks both PV output tiles byte for
byte in each invocation, alongside independent P FP8 pack checks.

`assemble_attention_head0_virtual.py` combines only the final P and PV
outputs from the two separately model-qualified invocations. The result
has pretrained head-0 shapes P `[50,163]` and BF16 output `[50,64]`.
Both calls together take 27,106 modeled cycles on this task's compiler
branch. Against an independent quantized FP32 full-head oracle, maximum
absolute differences are 0.01256 for P and 0.00621 for output; against
the unquantized source they are 0.02452 and 0.01805. The aggregate target
and receipt are `attention_head0_virtual_target.bin` and
`attention_head0_virtual_receipt.json`. These prove full head-0 kernel
arithmetic across two resident invocations. Q/K/V panels are staged
source fixtures; connecting the projection producer, scheduling all 15
heads, and running on silicon remain separate work.

On the main task's merged compiler, the same virtual image and independent
head target replayed exactly for both query invocations at 6,306 cycles
each, or 12,612 modeled compute cycles for all 50 queries. The second
invocation retains 14 finite dummy rows whose outputs are discarded; all
50 valid rows have the source mask. The
[optimized aggregate receipt](attention_head0_virtual_optimized_receipt.json)
binds the two replayed program and target hashes and the same 50×163 P and
50×64 BF16 output artifact. Immutable Q/K/V staging time is excluded.
The [connected V projection proof](v_projection_attention_connected.md)
replaces the first 32 prefix V rows/head-0 columns with a complete K960
pretrained VLM projection, FP8 pack, and transpose computed on Atlas before
the first attention invocation. The same model core carries that V tile in
VMEM; both programs match independent target arithmetic and full-memory
checks twice, with no host numerical intermediate. Other V tiles and the
Q/K/RoPE producers remain source staged.

The captured first flow-step expert head has QK operands
`[1,15,50,64] @ [1,15,64,163]` and PV operands
`[1,15,50,163] @ [1,15,163,64]`. This work selects head 0.
The real operation has 50 queries, 163 keys, head width 64 and output width
64. The earliest executable diagnostic had 32 queries, 32 keys, K width 32
and output width 32. Its `1/sqrt(32)` unmasked normalization was a diagnostic
policy. The newer first-query-block compiler result above uses the real
`1/sqrt(64)` scale, source mask and all 163 keys.

## Exact tile-count and VMEM allocation for a full head candidate

With 32×32 matrix tiles, the head requires two query blocks, six key blocks,
two QK reduction blocks and two PV output blocks. That is 24 MXU0 QK tile
matmuls and 24 MXU1 PV tile matmuls, before any retries or producer work.
The last query block has 14 padded rows; the last key block has 29 padded
columns. Padding must be excluded from softmax and from the externally
visible output.

The following conservative byte layout stores padded tensors and one byte
per mask element. It is an allocation sketch, not a lowered full-head
program. Weight buffers are **output-major N×K** in VMEM, matching Atlas's
weight-buffer rows.

| VMEM range | Bytes | Padded shape and type |
| --- | ---: | --- |
| `0x01000..0x01fff` | 4,096 | Q FP8, 64×64 |
| `0x02000..0x04fff` | 12,288 | K weight FP8, 192×64 |
| `0x05000..0x07fff` | 12,288 | V weight FP8, 64×192 |
| `0x08000..0x0dfff` | 24,576 | score BF16, 64×192 |
| `0x0e000..0x10fff` | 12,288 | probability FP8, 64×192 |
| `0x11000..0x12fff` | 8,192 | output BF16, 64×64 |
| `0x13000..0x14fff` | 8,192 | Q producer BF16, 64×64 |
| `0x15000..0x1afff` | 24,576 | K producer BF16, 192×64 |
| `0x1b000..0x20fff` | 24,576 | V producer BF16, 64×192 |
| `0x21000..0x23fff` | 12,288 | mask bytes, 64×192 |

The table occupies exactly 143,360 bytes (`0x23000`) between `0x1000` and
`0x24000`, before two optional guard words and any extra scratch. This is
below the user's 1 MiB VMEM budget. If a BF16 additive mask is required,
its padded buffer is 24,576 bytes instead of 12,288, for 155,648 bytes
before scratch. Neither allocation establishes a working mask encoding.

The practical program-image ceiling is 65,536 bytes. The currently
model-qualified connected tile with one device-side Q producer is 496
bytes; a full-head image has **no measured size yet**. A looped schedule is
needed to avoid unrolling the 48 matrix dispatches and six-key softmax into
an unverified image. The budget check for that image is a required next
gate, not a claim made by this tile.

## Executable boundary added here

`attention32_runtime_q_pack_vmem.mlir` reads a source-derived BF16 Q tile
from VMEM `0x2c00..0x33ff`, packs it on Atlas at E8M0 code 121, writes the
FP8 Q tile to `0x1000..0x13ff`, and consumes that tile in the existing
QK → VPU softmax/P pack → PV path. K and V remain prepacked fixture inputs.
The image has no DMA or host numerical intermediate. It uses 9,216 touched
VMEM bytes and a 496-byte image. This verifies one producer-to-contraction
boundary; it does not implement Q/K/V projection, RoPE or the full head.

`profile_attention32_pretrained_vmem.py --guarded --runtime-q` makes a
source BF16 tile with independent FP32-to-BF16 ties-to-even rounding, then
checks an independent finite-normal E4M3 pack oracle against the captured
TorchAO FP8 Q bytes. Two pinned `npu_model` runs must reproduce those bytes
and the earlier exact target output and probability tiles. The FP32 32-key
reference remains a separate numerical diagnostic. The model receipt is in
`evidence/attention32-runtime-q-pack-vmem-model-v1.json`.

The 496-byte image took 3,843 modeled cycles and 1,045 instruction ticks.
MXU0, MXU1 and VPU were busy for 161, 101 and 862 cycles respectively
(4.19%, 2.63%, 22.43% of runtime). DMA remained idle. The device-generated
Q FP8 bytes exactly matched the independent pack oracle and captured
TorchAO bytes. The output and both probability tiles exactly matched the
previous pinned target-model snapshot. Against the 32-key FP32 reference,
the largest absolute differences were 0.00437 for P and 0.000562 for PV.
The serialized scalar probability relayout still limits utilization.

## Precise remaining boundary

The [full pretrained head-0 source fixture](../../../../model2mlir/workloads/smolvla/fixtures/attention_full_head0/receipt.json)
now captures Q50×64, K-transpose64×163, source probabilities50×163,
V163×64, scaled QK scores, output50×64, and the actual broadcast mask50×163.
It contains 6,925 enabled and 1,225 disabled mask entries. The exporter
checks that the captured QK, mask and softmax exactly reproduce the PV input.
For this step, query row `q` enables keys `0..(113+q)`; device execution must
still use the captured mask or validate this pattern before specializing it.
TorchAO E8M0 selection is Q/K/V code121 and P code117. This is source
evidence, not an executable full-head Atlas image.

`attention64_masked_two_key_tiles.mlir` is the next connected executable
slice: queries `0:32`, the **full 64-wide** QK reduction, keys `96:160`,
true fixture mask, cross-key softmax across both 32-key tiles, and PV into
output columns `0:32`. The program does four MXU0 matmuls, two MXU1
matmuls, and keeps QK scores, mask application, normalization and PV on
Atlas. Q/K/V are prepacked fixture operands for this contraction test; they
are not runtime projection outputs. The mask has 1,072 valid and 976 invalid
lanes, including a completely masked second key tile in early rows.

The 952-byte image touches 18,432 VMEM bytes from `0x1000..0x57ff`, with
untouched guard words at `0x0ffc` and `0x5800`. Two pinned RTL-numerics
`npu_model` runs exactly reproduce the committed target VMEM snapshot. The
independent 64-key FP32 softmax oracle has maximum absolute P/PV differences
of 0.01433/0.00612; every masked FP8 P lane is zero. The image took 7,981
modeled cycles and 2,089 retired instructions. MXU0/MXU1/VPU busy cycles
were 578/169/1,529, or 7.24%/2.12%/19.16% of runtime. The two scalar
probability relayouts and fixed serial delays are the present utilization
cost. The exact receipt and target snapshot are adjacent to the source.

The independent oracle normalizes **only keys 96:160**. It cannot be
compared elementwise to the pretrained full 163-key probability or output:
those have a different denominator and additional PV terms. This slice is
not a full head or a full layer.

`attention64_masked_two_key_tiles_runtime_q.mlir` adds a resident BF16 Q
producer for the same slice. It packs both 32×32 Q halves at E8M0 code 121
before QK, and the generated FP8 bytes match the captured TorchAO bytes
and an independent BF16-to-E4M3 oracle exactly. Its connected P and PV
bytes exactly match the prepacked-Q image. The image is 1,068 bytes and
uses 22,528 VMEM bytes, including 4,096 bytes of source Q BF16. Two pinned
model runs took 8,648 cycles and 2,118 retired instructions; MXU0/MXU1/VPU
were busy 578/169/1,661 cycles (6.68%/1.95%/19.21%). The profiler also
checks the P pack from BF16 with an independent finite-normal E4M3 encoder
and the final PV BF16 power-of-two scaling independently. This still does
not include the projection producing BF16 Q or K/V producers.

## All 163 keys for the first query block

`attention_fullkeys_32q.mlir` is a hand-generated machine-stream reference
for queries `0:32`, all 163 source keys, the full K64 reduction, and output
columns `0:32`. It stages BF16 Q, packs it on Atlas, then performs six QK
key tiles. Three device passes store masked logits, combine one row maximum
over all keys, combine one row denominator over all keys, and normalize/pack
P before six accumulated MXU1 PV tiles. The final key tile has three real
keys and 29 padded lanes; the source mask and padding both become BF16
negative-infinity additive masks. No host numerical intermediate, DRAM, or
DMA is used.

The 3,484-byte image touches 75,776 VMEM bytes. Two pinned RTL-numerics
model runs plus a later exact snapshot replay produced 26,976 cycles and
the same output/P bytes. All masked and padded P lanes are exactly zero.
Against an independent quantized FP32 reference using the true 163-key
mask, maximum P/PV absolute differences are 0.01256/0.00325. Against the
unquantized pretrained source, those differences are 0.01781/0.01430.
The modeled busy fractions are MXU0 6.43%, MXU1 1.63%, VPU 16.78%.
The 18 issued matrix tiles represent 589,824 issued MACs, or 21.86 per
cycle; 4,144 valid query-key pairs imply 397,824 mask-useful QK+PV MACs,
or 14.75 per cycle. The six scalar probability relayouts and repeated
VMEM staging dominate elapsed time. This remains a partial head because
18 further query rows and 32 further value columns are unexecuted.

The full 32-query image is **hand-generated machine IR**. `atlas-opt`
machine and timing verifiers and `atlas-emit` checked it; this is not a
Merlin-to-Atlas virtual-IR compilation result. The registered
`--atlas-compile` pipeline correctly rejects this machine stream because
it expects virtual IR with boundary inputs. Its boundary-DMA conversion,
virtual weight reuse, and DMA-wait passes do not apply to this VMEM-only
stream. The machine list scheduler requires an untimed input, so we stripped
manual delays for a candidate; it passed machine/timing verification but
did not halt in the pinned model within 100,000 cycles. That candidate is
not a qualified optimization. The next compiler task is a virtual-IR
representation of resident Q/K/V, masked cross-key reduction, and PV with
an explicit VMEM-only boundary, then the registered optimized pipeline.

The all-key first-query-block reference proves two K32 products per QK
score tile, device mask application, row maxima and denominators across
six key blocks, and six accumulated PV key tiles. The second query block
has 18 valid and 14 padded rows; its last key tile contains valid keys and
still needs an executable test. The second value-column block, K/V producer
packing, actual projection and RoPE path, and compiler lowering remain
separate integration work. No board run is claimed.
