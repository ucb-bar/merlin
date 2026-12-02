# π₀.₅ measured Q/K/V error through source attention math

The isolated real-checkpoint Q, K, and V projection programs already have
repeated, independently verified `npu_model` outputs. This analysis unpacks
their physical BF16 tiles, restores the pinned E8M0 scale products, and
substitutes each measured output into the captured expert layer. PyTorch then
performs the source F32 rotary transform, prefix-cache join, score scale,
additive mask, softmax, P·V, and O projection. The source-only reconstruction
matches the captured score, P·V, and O output byte for byte.

| Measured projection outputs | Score RMS error | Probability RMS error | P·V RMS error | O output RMS error |
| --- | ---: | ---: | ---: | ---: |
| Q | 0.12647 | 0.000799 | 0.02879 | 0.04423 |
| K | 0.03262 | 0.000038 | 0.00551 | 0.01326 |
| V | 0 | 0 | 0.00168 | 0.00318 |
| Q+K | 0.13451 | 0.000796 | 0.02644 | 0.03453 |
| Q+V | 0.12647 | 0.000799 | 0.02828 | 0.04215 |
| K+V | 0.03262 | 0.000038 | 0.00665 | 0.01579 |
| Q+K+V | **0.13451** | **0.000796** | **0.02628** | **0.03364** |
| Q on MXU1 | 0.02470 | 0.000180 | 0.00584 | 0.00692 |
| Q on MXU1 + K + V | **0.04178** | **0.000184** | **0.00898** | **0.01767** |

The source score, probability, P·V, and O output RMS magnitudes are 3.67580,
0.01082, 0.34525, and 0.38665 respectively. Thus the Q+K+V substitution's
O error is 8.70% of source O RMS. Q dominates this particular seeded input's
score error, while Q and K errors partly cancel at the O output. These are
one-input numerical sensitivities, not a calibrated model error distribution.
The hand-scheduled MXU1 Q diagnostic uses the **same physical E4M3 inputs** as
the selected MXU0 Q program. Its Q projection source RMS error is 0.02307
versus 0.10378 for MXU0; its complete Q body takes 7,410,048 versus
7,421,545 model cycles. Substituting the measured MXU1 Q, K, and V outputs
reduces the offline O error from 0.03364 to **0.01767 RMS** (4.57% of source
O RMS). The semantic compiler has **not selected MXU1** for this projection,
and this is not a composed device attention run.

The Q/K/V programs use the earlier isolated **BF16→E4M3 with explicit E8M0
scales** contract. The selected one-layer application instead uses direct
**F32→E4M3 at scale zero** for these regions. Its measured Q/K/V outputs have
not been propagated through downstream device programs. The separately
measured Q·Kᵀ, scale, softmax, P·V, and O path in this package starts from
**source Q/K/V**. These two experiments cannot be added into a complete
attention or layer latency or accuracy result.

`analyze_pi05_measured_qkv_propagation.py` hashes the source fixtures, each
physical Q/K/V model output, each profile and scale contract, and checks
their recorded numerical error before the factor analysis. The report and
raw operands are embedded in the presentation package. The next numerical
gate is a single consistent per-region precision policy followed by
source-equivalent device execution through attention and residual addition.
