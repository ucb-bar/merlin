# π₀.₅ application projection quantization gap

## Hardware-format status

The current full-application compile is **not yet an Atlas-native quantized
model**. Its source graph is F32. The selected application boundary converts
F32 operands in generated host C directly to finite-normal E4M3, with one
global activation/weight exponent pair (+3/+11 in the retained compiled
probe), and restores the BF16 MXU result by exponent −14. This exercises real
Atlas E4M3 MXU0 and BF16 output programs, but the conversion is a diagnostic
compiler policy. The pinned `npu_model` experiments use the RTL `FP8Pack`
conversion on BF16 inputs with explicit E8M0 scale codes. Their E4M3 codes can
include exponent-15 values that the application boundary rejects. The
model2mlir TorchAO `fp8` scheme is also not an Atlas E4M3/E8M0 contract.

The required next implementation is an explicit Atlas quantization contract
per compiled region: BF16 input rounding, E8M0 activation and weight scales,
RTL-compatible FP8 packing and admission, BF16 MXU output, and scale
restoration. Projection, QK, P·V, convolution, and VPU operations need their
own region decisions rather than one projection scale pair. Numerical model
quality is a separate qualification step.

The compiled one-expert-layer application is a diagnostic semantic lowering.
Its seven projection regions currently convert F32 operands directly to
finite-normal E4M3 with **scale zero**. The earlier isolated real-weight
projection experiments use source F32 rounded to BF16 and then `npu_model`
RTL FP8 conversion with explicit E8M0 activation and weight scales. These are
different numerical contracts. Their model timing receipts are useful for
shape and memory analysis, but their accuracy is **not** the accuracy of the
selected whole-layer application.

`audit_pi05_application_projection_scales.py` reads the selected application
manifest, each source activation and checkpoint weight, and the captured
source output. It compiles the exact generated application C boundary for
each projection and checks every output E4M3 code against Merlin's recorded
conversion spec. It then computes a format-only F32 dot product on the
decoded E4M3 values. The comparison below is against the same source output
for each row. No complete application or seven-projection device run is
claimed by this format-only audit.

| Projection | Selected scale-zero format RMS | Isolated scaled format RMS | Ratio | Selected weight codes zero |
| --- | ---: | ---: | ---: | ---: |
| Q | 0.08238 | 0.01775 | 4.64× | 33.8% |
| K | 0.07963 | 0.01698 | 4.69× | 34.1% |
| V | 0.08773 | 0.01907 | 4.60× | 31.9% |
| O | 0.09614 | 0.01418 | 6.78× | 49.7% |
| gate | 0.14423 | 0.03463 | 4.17× | 33.8% |
| up | 0.14391 | 0.03515 | 4.09× | 33.8% |
| down | 0.50709 | 0.05199 | 9.75× | 62.5% |

The selected O input generated C and the format-only calculation agree on all
102,400 activation codes and 2,097,152 weight codes. The other six selected
generated C boundaries also agree element by element. The source outputs
come from one pinned public checkpoint expert layer with seeded synthetic
hidden state, prefix cache, conditioning, and mask. These numbers therefore
identify a concrete compilation policy gap, not a representative model
accuracy estimate.

The existing `atlas-mlir` diagnostic application policy has an
`operand_scale_exponents` pair, but it applies **one pair globally** to every
contraction region. The [global projection scale probe](GLOBAL_PROJECTION_SCALE_CANDIDATES.md)
finds that +3/+11 is a plausible shared pair for **these seven projections**
on this one input, with a worst format-only error of 3.81% of source output
RMS. A +3/+11 diagnostic application now compiles 48 device segments;
[Q and down projection bodies](COMPILED_GLOBAL_SCALE_DIAGNOSTIC.md) have
independently verified model output. Their MXU0 RMS errors are 4.31% and
4.61% of source output RMS, versus 1.42% and 1.65% format-only. A same-byte
hand-scheduled MXU1 Q diagnostic reaches 1.52% RMS; semantic compilation
has not selected it. The attention score and probability
contractions have different operand ranges; P·V already shows substantial
probability underflow at scale zero. A sound route should test remaining
regions and, where required, carry per-region precision decisions
from Merlin's model decomposition to the Atlas application plan, with
generated C input scaling, output unit restoration, admission checks, and
source-layer error verification. Calibrating choices requires representative
inputs; the isolated scale choices here are diagnostics on one seeded run.

The isolated `npu_model` RTL `FP8Pack` operands include 2,085 exponent-15
E4M3 codes that the selected application's finite-normal input policy would
reject. The isolated timing and accuracy receipts describe their own bytes,
but those bytes are not interchangeable with the selected application input
contract. The global-scale probe records the per-projection counts and
converter difference.

The staged attention P·V result is also affected: with the selected scale-one
conversion, only about 1.05% of probability E4M3 codes are nonzero. A +8
probability scale shift cuts the format-only value-product error substantially,
but it has not been compiled or measured. See
`STAGEWISE_ATTENTION_VALUE_PRODUCT.md` for exact numbers and receipts.
