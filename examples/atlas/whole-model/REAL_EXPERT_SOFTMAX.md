# π₀.₅ expert attention softmax: source values on a compiled Atlas region

The conditional one-layer π₀.₅ application emits a finite-mask softmax as
`region_117`. This experiment exercises its generated host C input admission
and packing, then runs its **complete 400×1018 softmax region** on pinned
`npu_model` `47b8599` with `numerics="rtl"` and the VCS-calibrated
`CurveMemoryBackend`. The 400 rows are eight attention heads times 50 suffix
queries. This is one device operator, not a complete attention block, expert
layer, denoising step, or model run.

## Source and host boundary

The [host preparation receipt](evidence/pi05-expert-softmax-prepare-v3.json)
reconstructs all 407,200 attention scores from the public checkpoint layer's
staged Q/K projection outputs, prefix keys, positions, and RoPE frequencies.
Their range, BF16 rounding difference, and softmax proxy statistics match the
pinned PyTorch source report exactly. The source mask contains only f32 codes
`0x00000000` and `0xff333332`, with 534 allowed columns per row.

The probe extracts and compiles the actual generated `region_117` C admission
and BF16 score/keep packing functions. They accept every source score and mask
value and produce the independently expected BF16 bytes. They reject an
invalid mask value, a fully excluded row, and a NaN score. This checks the
host input boundary for the seeded source case; it does not execute the RV64
host application.

## Device-model measurement

The [device receipt](evidence/pi05-expert-real-softmax-v6.json) binds the
compiled 5,941-word program, row-loop plan, packed source bytes, calibrated
DMA curve, and raw output. Two independent cold runs returned identical
output bytes and **7,073,477 model cycles**. Each read **5,724,160 B** and
wrote **3,407,872 B** through DMA. Physical input staging contains 851,968 B
each of score and keep tiles; the program also moves intermediate values.
These are device-model cycles and physical DMA transfers, without host
dispatch or RTL timing.

The [independent verifier](evidence/pi05-expert-real-softmax-verification-v1.json)
compiles the generated C tile packers and reconstructs the entire model DRAM
input image byte for byte. It then uses the generated C scatter routine to
decode all physical output tiles and compares every one of the **407,200**
probabilities with the PyTorch source softmax. All excluded positions are
exactly zero. The output's RMS difference from source is **0.00039004**
(3.61% of source probability RMS); the maximum absolute difference is
**0.03199**. Relative to a BF16-score PyTorch proxy, RMS difference is
**0.00038036**.

| Row probability sum | PyTorch source | Atlas device model |
| --- | ---: | ---: |
| Minimum | ~1.000000 | 1.014894 |
| Mean | ~1.000000 | 1.038389 |
| Maximum | ~1.000000 | 1.071525 |

**47 of 400 rows** exceed 1.05 on the device model. This normalization drift
is a numerical qualification issue for the selected BF16 tiled softmax policy
on this source case. It is not explained by mask leakage or a tile-address
mismatch in this check. A same-program RTL comparison and downstream layer
propagation are still required before attributing the drift to hardware or
deciding whether it is acceptable for model quality. Figure
`26_pi05_expert_real_softmax` and `pi05_expert_real_softmax_rows.csv` in the
meeting package retain the per-row distribution.

## Denominator arithmetic

The [source-attributed arithmetic replay](evidence/pi05-expert-real-softmax-denominator-analysis-v1.json)
recomputes the selected BF16 score subtraction, RTL-derived exponential LUT,
32 FP32-tree tile sums rounded to BF16, left-to-right BF16-chop tile accumulation,
RTL-derived reciprocal LUT, and BF16 products. It matches **all 407,200 device
output cells bit for bit**. The selected denominator averages **0.960835×** the
sum of those same exponentials; the reciprocal times that denominator averages
0.997623. This identifies repeated BF16 chopping of the accumulated tile sums
as the dominant measured normalization loss on these rows.

| Reduction of the same exponentials | Mean denominator / exact sum | Mean probability row sum | RMS error vs source |
| --- | ---: | ---: | ---: |
| Selected left-to-right BF16 chop, measured on device model | 0.960835 | 1.038389 | 0.00039004 |
| Balanced BF16 chop, initial arithmetic estimate | 0.989407 | 1.008160 | 0.00014891 |
| FP32 sum of BF16 tile sums, arithmetic estimate | 0.999996 | 0.997528 | 0.00012755 |
| FP32 sum of all BF16 exponentials, arithmetic estimate | 1.000054 | 0.997431 | 0.00012666 |

The replay's three alternative rows were arithmetic estimates. The balanced
variant was subsequently compiled and measured as described below; the FP32
alternatives remain uncompiled. Figure `27_pi05_expert_softmax_denominator`
retains the replay and its original evidence tiers.

## Explicit balanced policy on the device model

Merlin now forms a pairwise tree of the same 32 BF16 tile sums under a **distinct
numerical policy**. Atlas accepts that policy through its semantic softmax,
row-loop compiler, generated C package, and full diagnostic application. The
[one-expert-layer compilation receipt](evidence/pi05-one-expert-layer-balanced-softmax-emit-v1.json)
records all 48 regions emitted; its region 117 program is 6,166 words, versus
5,941 for the original policy. The original policy recompiles to its previous
program hash.

The new [generated host C preparation](evidence/pi05-expert-balanced-softmax-prepare-v1.json)
accepts the same source scores and mask and produces byte-identical BF16 inputs.
It still rejects the invalid mask, fully excluded row, and NaN score. Two
independent cold device-model runs returned identical cycles and output hashes.
The [profile](evidence/pi05-expert-balanced-softmax-profile-v1.json) and
[independent packing and output verifier](evidence/pi05-expert-balanced-softmax-verification-v1.json)
bind the generated C, 64 MiB I/O memory, calibrated DMA curve, RTL numeric mode,
and all 407,200 probabilities. The measured output hash **exactly matches** the
earlier balanced arithmetic estimate.

| Measured region 117 policy | Model cycles | DMA load / store | Mean row sum | Largest row sum | RMS error vs source |
| --- | ---: | ---: | ---: | ---: | ---: |
| Left-to-right BF16 chop | 7,073,477 | 5,724,160 B / 3,407,872 B | 1.038389 | 1.071525 | 0.00039004 |
| Balanced BF16 chop | 7,352,276 | 5,724,160 B / 3,807,232 B | 1.008160 | 1.025977 | 0.00014890 |

The balanced policy costs **278,799 model cycles (3.94%)** and reduces source
probability RMS error by **61.8%** on these seeded rows. The added DMA stores
come from its compiled scratch schedule. Figure
`28_pi05_balanced_softmax_device` and
`pi05_expert_balanced_softmax_rows.csv` compare the two measured programs.
Neither complete attention propagation nor full-layer, RTL, or board timing has
been measured, so this does not yet establish model quality or RTL speedup.

The next gate is to measure and qualify the Q·Kᵀ and value-product regions
with outputs propagated from the checkpoint-backed Q/K/V projections, then
run the O projection and compare the composed attention output with the
source layer. The current independent projection and softmax runs do not
establish that result.
