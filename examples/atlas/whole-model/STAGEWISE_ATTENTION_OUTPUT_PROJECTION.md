# π₀.₅ staged attention through output projection

This probe takes the measured outputs of eight π₀.₅ expert P·V GEMMs,
assembles the captured source head order, and passes the resulting
`[50,2048]` activation into the one-layer application's selected O projection.
The preceding Q·Kᵀ, score scaling, softmax, and P·V stages were measured
separately on pinned `npu_model`. Values were staged between device programs
with Python and the selected generated C converters. The Q/K/V projections
are still source-derived inputs; host ISA chaining, residual addition,
composed attention, and complete layer execution have not run.

The selected O region is application `region_149`, native `region_133`. Its
generated C input conversion matches all 102,400 measured P·V activation
E4M3 codes and all 2,097,152 source checkpoint weight codes. It uses direct
F32-to-E4M3 finite-normal conversion at scale zero on both operands. The
source reference is the captured O projection output of the same seeded
public-checkpoint expert layer. The source P·V reconstruction exactly matches
the captured O projection input, so source and staged head layouts agree.

The complete `[M=50,N=1024,K=2048]` selected program runs twice at
**7,327,593** and **7,327,566** `npu_model` cycles. The outputs are byte
identical and pass the strict 1×10⁻⁵ cycle spread criterion. Each run loads
8,388,608 bytes and stores 131,072 bytes; MXU0 useful peak fraction is
1.397%, and DRAM accounts for 78.7% of measured cycles. The model uses
`numerics="rtl"`, the pinned `47b8599` source tree, a 64 MiB I/O window,
and the VCS calibrated `CurveMemoryBackend` curve
`282d21803ca85445f4fa54eb9c502bf70ead13ad3c8adbb1e89fbe19a7325469`.
An independent verifier checked both physical outputs, program and input
hashes, model configuration, every format-only output cell, and sampled RTL
ordered FMA mirrors. This is model timing; no RTL or board timing was measured.

| Output-projection path | RMS error vs source O output | Tier |
| --- | ---: | --- |
| Measured P·V, F32 O weight | 0.07433 | F32 factor analysis |
| Selected E4M3 O activation, F32 weight | 0.07517 | Format only |
| Measured P·V, selected E4M3 O weight | 0.11977 | Format only |
| Selected E4M3 activation and weight | 0.12024 | Format only |
| Selected program on `npu_model` | **0.12088** | Repeated device model run |
| Isolated O scale choice (120/116) on measured P·V | 0.07591 | Format only, **uncompiled on this staged path** |

The source O output RMS is 0.38665, so the selected staged model error is
31.3% of source RMS. This is a concrete accuracy blocker for the current
diagnostic scale-zero application path. The standalone O projection measured
with its own source activation and scaled operands is a different experiment;
its numerical result cannot be substituted for this staged path. The
[application projection quantization audit](APPLICATION_QUANTIZATION_GAP.md)
quantifies the same policy mismatch across all seven expert projections.

`prepare_pi05_staged_o_projection_operands.py` reconstructs measured P·V
activation and checks the generated C boundary. `profile_complete_projection.py`
measures the selected native segment; `verify_real_matrix_receipt.py` audits
the physical model outputs; `analyze_pi05_staged_o_projection.py` recomputes
the factor analysis. The presentation package embeds their hashed receipts,
raw operands, program, and outputs. Its complete-layer count remains zero.
