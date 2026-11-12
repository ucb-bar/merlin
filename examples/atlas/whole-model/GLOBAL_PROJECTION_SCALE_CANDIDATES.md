# π₀.₅ global projection scales and input admission

The selected one-layer application converts all seven expert projections at
F32→E4M3 scale zero. Its diagnostic precision policy can also apply **one
activation/weight exponent pair globally** to every contraction. This probe
tests six such pairs on the captured source activation and checkpoint weight
of each projection, using the selected application's finite-normal E4M3
boundary and an ideal F32 dot product with the corresponding output scale
restored. The six-pair sweep itself is format-only. A separate +3/+11
diagnostic application has since compiled all 48 device segments, and its
generated C conversion has been checked for captured Q and down operands.
The [compiled projection measurements](COMPILED_GLOBAL_SCALE_DIAGNOSTIC.md)
verify the Q and down matrix bodies, plus a same-byte hand-scheduled MXU1 Q
comparison.

| Projection | Selected 0/0 RMS | Global +6/+10 RMS | Global +3/+11 RMS | Isolated-code pair mapped to application RMS |
| --- | ---: | ---: | ---: | ---: |
| Q | 0.0824 | 0.0177 | 0.0383 | 0.0412 |
| K | 0.0796 | 0.0168 | 0.0169 | 0.0203 |
| V | 0.0877 | 0.0196 | 0.0508 | 0.0541 |
| O | 0.0961 | 0.0141 | 0.0147 | 0.0151 |
| gate | 0.1442 | 0.0388 | 0.0351 | 0.0388 |
| up | 0.1439 | 0.0402 | 0.0369 | 0.0402 |
| down | 0.5071 | **0.8889** | **0.0574** | 0.0574 |

The +3/+11 pair is a **promising single projection-pair candidate on this
one input**: its largest format-only RMS error is 3.81% of that projection's
source output RMS. The +6/+10 pair is better for Q/K/V but produces 0.8889
RMS error on down. These six candidates are not an exhaustive optimum search,
and this calculation does not include MXU accumulation, residuals, or model
quality. It also does not show that per-region scales are needed **among just
these seven projections**. Attention score and probability contractions have
different operand ranges; the measured P·V path separately shows severe
probability underflow at scale zero.

The earlier isolated real-weight projection probes used `npu_model` RTL
`FP8Pack` on BF16 inputs with E8M0 codes. Their resulting operand bytes contain
**2,085 E4M3 exponent-15 codes** across the seven projections. The selected
application's finite-normal input boundary admits only exponent codes 1–14
and positive zero, so all 2,085 are **outside that selected compiler domain**.
For Q alone, the counts are 38 activation and 858 weight codes; for down,
1 activation and 433 weight codes. The isolated model timings and accuracy
remain valid **diagnostics for their own bytes and programs**, but those bytes
cannot be substituted as inputs to the selected application policy. Mapping
their E8M0 codes directly to the application's scale exponents also changes
the converter's saturation behavior, as the table shows.

`analyze_pi05_global_projection_scales.py` hashes the selected application
manifest, source fixtures, prior scale audit, and isolated operand manifests.
It checks the scale-zero format error against the generated-C audit, counts
every out-of-domain isolated code, and records all six candidate errors and
zero fractions. The presentation package embeds these receipts and the input
bytes. The compiled +3/+11 Q device output has 0.11580 RMS error despite
0.03826 format-only RMS error, so format choice alone does not resolve MXU0
accumulation. MXU1 on the same E4M3 bytes reduces Q source error to 0.04093
RMS, close to the format-only limit, but is not selected by the semantic
compiler. Down has 0.16060 RMS model output error versus 0.05737 format-only
RMS. The next gates are representative inputs and the attention probability
contract before a production policy is chosen.
