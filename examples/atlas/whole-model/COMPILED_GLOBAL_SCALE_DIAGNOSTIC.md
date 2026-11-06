# π₀.₅ compiled +3/+11 projection diagnostic

The one-layer π₀.₅ diagnostic application compiled with one F32→E4M3
activation/weight input exponent pair, +3/+11, and BF16→F32 output restore
exponent −14. Its report records 48 device programs and no full application
execution or numerical qualification. This changes the generated C source
converters and precision manifest; it is not a production scale choice.

Captured source activations and checkpoint weights for the Q and down
projections were converted with the generated C and checked byte for byte
against the compiler's Python conversion specification. Both operands stay
within the selected finite-normal E4M3 domain. Their ideal E4M3 output error
on this one input is 0.03826 RMS for Q (1.42% of source RMS) and 0.05737 RMS
for down (1.65%).

The complete Q matrix body ran twice on the pinned `npu_model` at revision
`47b8599`, with `numerics="rtl"` and the VCS-calibrated `ee290sim_vcs_probe`
DMA curve. It took 7,421,545 and 7,421,518 model cycles, with identical
physical output bytes. The independent verifier checks program and operand
hashes, every panel and output byte, source and format comparisons, sampled
RTL-FMA arithmetic, and cycle repeatability. Actual Q output error is
**0.11580 RMS (4.31% of source RMS)**, versus **0.03826 RMS format-only**.
The MXU0 accumulation contributes materially; improving the F32→E4M3 input
format alone does not qualify Q.

The same E4M3 Q operand bytes also ran through the full 128-tile
hand-scheduled MXU1 program. Two repeats each sum to **7,410,048** model
cycles, and the independent checker verifies **640 sampled arithmetic cells**.
Its actual Q source error is **0.04093 RMS (1.52% of source RMS)**, close to
the 0.03826 format-only RMS and much lower than MXU0's 0.11580 RMS.
The semantic compiler has not selected MXU1 for Q, and the tiled launch
schedule does not isolate a device-unit speed difference.

The compiled down projection ran twice: **14,561,129/14,561,102** model
cycles, identical physical output bytes, and independent verification of
its complete matrix output and sampled RTL-FMA arithmetic. Its actual
source error is **0.16060 RMS (4.61% of source RMS)**, versus **0.05737 RMS
(1.65%)** for format-only E4M3. This independently confirms that MXU0
accumulation remains a quality limit for the +3/+11 application pair.

These measurements are separate GEMM bodies, not a connected attention
block, expert layer, or model. Model cycles are not RTL or board cycles.
Attention score and P·V operands need their own scale policy before the
compiled application can be numerically qualified.
