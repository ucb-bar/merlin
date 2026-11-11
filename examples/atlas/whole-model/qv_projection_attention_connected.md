# Resident Q and V producers feeding full-key attention

This offline proof extends the [connected V tile](v_projection_attention_connected.md)
with the first 32 expert Q rows, all 64 head-0 channels and complete K720.
The pinned source `q_proj` has a `50×720` input, `960×720` weight and no bias.
The first 32 rows use E8M0 activation/weight codes 122/116, with 16 zero
lanes padding K720 to 23 K32 panels. The source flow applies RoPE at
positions **113..162**; `capture_q_projection_prefix32.py` checks that this
source projection followed by `apply_rope` reproduces all 50 captured Q rows
exactly. The qualified device program uses the first 32 positions, 113..144.

`build_q_projection_rope_prefix32_virtual.py` emits resident Atlas virtual
IR for both N32 projection halves, then restores the `2^-16` MXU scale. It
loads static BF16 sine/cosine tiles from VMEM and performs RoPE with VPU
multiply, subtract and add. The resulting Q halves are saved directly to
the existing attention input slots at `0x84000` and `0x84800`. The source
trigonometric constants are prepared once from positions; neither Q nor V
projection results leave VMEM.

The three registered `--atlas-compile` images execute on one pinned model
core in this order: complete-K960 V projection plus transpose, complete-K720
Q projection plus RoPE, then the full-163-key masked attention program for
the first 32 query rows and all 64 output channels. Between the first two
programs, the runner uploads **only immutable Q activations, FP8 weights and
static sine/cosine constants** into reused staging slots. It never uploads
computed Q or V. The three images are 3,320/4,744/2,088 bytes, require no
DRAM or DMA, and fit the practical 64 KiB IMEM budget individually. The
staging region ends at VMEM byte `0xac800`, below the 1 MiB capacity.

The [source capture receipt](q_projection_prefix32_source_receipt.json),
[connected model receipt](qv_projection_attention_connected_receipt.json)
and [34,816-byte target](qv_projection_attention_connected_target.bin)
pin all source, compiler, selected RTL, model, numerical and memory bytes.
Two runs with different randomized initialization seeds match a separate
ordered BF16 MXU0 projection oracle, both pre-RoPE tiles, both rotated Q
tiles, the FP8 V transpose, the independent FP8 P pack and integer MXU1 PV
oracle. The entire 1 MiB VMEM is checked after each phase; masked and padded
P lanes are zero. Atlas RTL VPU multiply rounds to nearest BF16, whereas
VPU add/sub **truncate the upper 16 bits of the FP32 result**. The independent
Q oracle uses that exact distinction; ordinary BF16 add/sub gives hundreds
of wrong bytes.

The V/Q/attention phases take 27,353/7,652/6,306 cycles and retire
23,338/1,185/521 instructions. In Q production, MXU0 is busy 6,094 cycles
(79.64%) and VPU 6,706 (87.64%). In attention, MXU0/MXU1/VPU are busy
1,274/849/4,836 cycles (20.20%/13.46%/76.69%). The Q BF16 result differs
from source FP32 by at most 0.23342; the P FP8 result differs from an
independent quantized FP32 masked softmax by at most 0.01078 and the output
from quantized FP32 by 0.00470. The source FP32 output drift is at most
0.02273. This measures arithmetic policy; no model-quality claim follows.

The executable boundary is still **partial**: K and most V panels are
source-staged, query rows 32..49 run in a separate invocation, and only the
first V panel is produced on device. No board was used.

## Qualified XLU transpose

`build_v_projection_prefix32_virtual.py --transpose xlu` replaces the V
producer's 1,024 indexed byte loads/stores with one
`atlas.virtual_xlu_transpose`. The registered compiler emits one selected
`VTRPOSE.XLU` instruction. The separate
[XLU receipt](qv_projection_attention_xlu_connected_receipt.json) records
two seeded runs of the same three-program chain. They match the **same
34,816-byte target hash** and exact full-VMEM states as the scalar version
after every phase, including FP8 input/transpose bytes and both PV tiles.

The V image shrinks from 3,320 to 3,156 bytes. V cycles fall from 27,353
to 4,684 (5.84× faster), while total Q+V+attention cycles fall from 41,311
to 18,642 (2.22× faster). V phase MXU0/VPU are busy 3,999/4,254 of 4,684
cycles (85.38%/90.82%); XLU is busy 66 cycles. This removes the scalar
transpose bottleneck for the qualified panel. The first attention V slot
still receives the exact same bytes in VMEM.
