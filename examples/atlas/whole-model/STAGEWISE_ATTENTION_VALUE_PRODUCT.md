# π₀.₅ staged attention value product

This probe extends the measured expert attention path from Q·Kᵀ through score
scaling, balanced masked softmax, and the eight P·V GEMMs. Each device program
is run separately on `npu_model`; Python and generated C pass output values
between stages. It is **not** an application, host ISA, full attention, layer,
RTL, or board latency measurement. The Q/K/V projections that produced the
source operands are measured separately and are not fed into this chain.

## Source binding and selected execution

The source layer is a seeded run with weights from the public π₀.₅ checkpoint.
Its V projection output and 968-token prefix value cache form one shared
`[1018,256]` GQA value matrix. A torch reconstruction of source softmax P·V
matches every byte of the captured `[50,2048]` output-projection activation.
The compiled application maps P·V to `region_140`, native segment `region_124`.
Its selected generated C converter produces the same E4M3 bytes as the
Python boundary for all eight measured softmax heads. Both operands use the
diagnostic E8M0 code 127 (scale one), with no dynamic scale choice.

Each head is a `[M=50,N=256,K=1018]` GEMM. The pinned `npu_model` revision is
`47b8599`; numeric mode is `rtl`, and the DMA backend is the VCS calibrated
`CurveMemoryBackend` curve with SHA-256
`282d21803ca85445f4fa54eb9c502bf70ead13ad3c8adbb1e89fbe19a7325469`.
The same 64 MiB I/O window used at compilation is used here. All eight heads
ran twice, loaded 1,048,576 bytes, and stored 32,768 bytes each. Every first
sample took **927,785 model cycles** and every second sample took **927,758**;
output bytes repeated exactly. The 27-cycle spread is about 2.91×10⁻⁵ and
**fails** the strict 1×10⁻⁵ repeatability threshold. MXU0 useful work is
1.37% of nominal peak, and the DRAM resource charge is 78.9% of measured
cycles. These are per-head measurements on separately restarted launches;
eight-head sums are not application latency.

The independent verifier checked both physical outputs, all model/operand/
program/memory hashes, the complete selected E4M3 format-only result, and
four sampled ordered RTL FMA mirrors per head. The device output differs from
the selected format-only torch contraction by 0.00075–0.00176 RMS across
heads. Its RMS error against the original source P·V is 0.05385–0.07704.

## Operand and scale ablation

The following values are means of eight per-head RMS errors versus source
P·V; they are not combined across heads before taking RMS.

| Operand path | Mean RMS error | Evidence |
| --- | ---: | --- |
| Measured softmax P, original F32 V | 0.03863 | Format-only math; isolates upstream probability error |
| Source P, E4M3 V | 0.00897 | Format-only math; isolates value conversion |
| Measured P and E4M3 V | 0.03953 | Format-only math |
| Selected E4M3 P and V, scale one | 0.06171 | Format-only math; device mean is approximately 0.06172 |
| Hypothetical P input shift +8 and compensating scale 2⁻⁸ | 0.04027 | Format-only math, **uncompiled and unmeasured** |

Only 1.05% of selected probability E4M3 codes are nonzero on average, since
the converter flushes subnormal values and probabilities are small. A +8
power-of-two input shift raises this to 26.67% and reduces format-only P·V
error by about 34.7%. The shift is a candidate quantization contract, not an
existing compiled route: it needs source semantics, host admission, device
scale handling, and measured verification before adoption. Even with this
shift, upstream probability error remains approximately 0.03863 RMS. The
softmax input score path and its scaling therefore remain material accuracy
work.

## Reproduction and package

Run `prepare_pi05_value_product_operands.py` with the source projection,
application input, original softmax, and measured softmax fixtures, then run
`profile_complete_projection.py --real-matrix-operands` against each
`segments/region_124` head and `verify_real_matrix_receipt.py` on each raw
output. `analyze_pi05_value_product_factors.py` reproduces the format-only
attribution and hypothetical scale sweep. The presentation package embeds
the eight per-head manifests, raw outputs and receipts, selected program and
generated host C, source V and prefix V, captured output-projection input,
factor analysis, and a CSV and figure. Its manifest hashes each evidence
file. No complete attention or layer performance field is populated.
