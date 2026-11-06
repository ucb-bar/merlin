# Measurements that would answer whether Atlas runs Gemma 2 2B and π₀.₅ well

The unit of comparison is a **repeated layer at a real model shape**. Report
both its latency and how often it runs in the chosen workload. The pinned
[shape contract](shape_contracts.json) uses Gemma prefill at 128 tokens, 32
decode steps, and π₀.₅ with three 224-pixel images, a 200-token prompt,
50 action tokens, and 10 denoise steps. Counts are workload assumptions;
separate other sequence lengths and image configurations into new workloads.

## First measurements on RTL and hardware

1. **End-to-end critical path.** Measure wall-clock prefill, one decode token,
   π₀.₅ image/prefix processing, one denoise step, and the full 10-step action
   loop. Split each into host preparation/dispatch, transfer, and device time.
   Report warm and cold runs, p50/p95 over repeated runs, and whether weights
   and KV cache remain resident. This prevents a fast kernel from hiding a
   slow repeated launch or transfer path.
2. **Composed layer timing.** Measure projection + norm + RoPE + attention +
   output projection + residual, and FFN gate/up + activation + down +
   residual, with source-equivalent dataflow. Include Gemma's attention
   softcap and π₀.₅'s vision patch embedding. Report latency and output error
   for each layer; the current isolated matrix bodies cannot answer this.
3. **Dominant isolated kernels.** For each exact model geometry, record cycles,
   instructions, transferred bytes, occupancy or idle cycles if exposed,
   program bytes, launch count, and peak live device memory. Pair RTL cycles
   with the same request's `npu_model` model cycles and a hardware timing when
   available. Never label model cycles as measured RTL or board cycles.
4. **Model-weighted contribution.** For each exact shape, multiply measured
   *composed layer* time by the number of calls in that workload. Keep
   dispatch and transfer explicit and avoid summing overlapping operations.
   Rank by critical-path time and by error contribution. Gemma decode has
   1,664 gate/up calls at `(M,N,K)=(1,9216,2304)` in the 32-step plan;
   π₀.₅ has 360 expert gate/up calls at `(50,4096,1024)` and 36 prefix
   gate/up calls at `(968,16384,2048)`. These counts make different shape
   regimes important for different reasons.

For every result, retain the model/checkpoint/input hash, exact shapes and
operand dtypes, E8M0 scales, compiler/runtime/RTL revisions, generated binary
hash, cycle definition, and warmup/repetition policy. Include a source
reference output and identify whether the result is compiler-only,
`npu_model`, RTL simulation, FireSim, or board measurement.

## Shape and operand ablations

Change one factor at a time around each observed model shape, then add a small
cross-factor grid only where a boundary or interaction matters. Include exact
model points alongside neighboring values that cross tile boundaries.

| Family | Shape axes | Operand/numeric axes | Main outputs |
| --- | --- | --- | --- |
| GEMM / GEMV | M batch or tokens; N output width; K reduction width; transpose and weight residency | A/W FP8 E4M3 vs BF16 source, E8M0 scale, outlier range, sparsity, bias and fusion | cycles, effective FLOP/s, bytes, launches, output error |
| Attention | query/key length, head depth, head count, KV groups, cache length, causal/sliding window | Q/K/V scales independently, mask density, softcap, RoPE, cache format | full layer cycles, score/softmax/value split, cache traffic, output error |
| Patch convolution | image count and resolution, input/output channels, kernel and stride, patch count | image/weight scales independently, image distribution, bias | cycles, patch throughput, im2col/transfer cost, output error |
| Norm/activation/fusion | hidden width, token count, fused projection width | input scale, reduction order, epsilon, activation approximation | cycles and error with/without fusion |

The first GEMM grid should compare decode `M=1,31,32,33`, expert
`M=49,50,51,63,64,65`, and each anchor's N/K neighbors. The first
attention grid should compare score bodies around Gemma `(1,160,256)`,
π₀.₅ expert `(50,1018,256)`, and vision `(256,256,72)`, then repeat the
interesting boundaries with **complete attention**. For convolution, the
observed π₀.₅ patch request is `(B,Cin,H,W,Cout,Kh,Kw,stride)=
(1,3,224,224,1152,14,14,14)`; shape variation must wait for an admitted
source-equivalent convolution route.

Run operand scale sweeps on real activation distributions, layer by layer,
with the checkpoint's real weights. Report clipping, values flushed to zero,
absolute and relative error distributions, and final task-quality change.
The current single public image only probes patch-format sensitivity; the
action projection currently has a seeded synthetic activation. Neither is a
calibration set. The useful outcome is a latency/error Pareto curve for each
candidate quantization and fusion plan, followed by the full model's quality
at the selected plan.

## Current evidence and missing measurements

The source-derived [decomposition](decompose_shapes.py) identifies 89
family/phase rows. Observed FX exports cover Gemma prefill/decode and π₀.₅;
the diagnostic compiler accepted the observed GEMM shapes and isolated
attention matrix bodies. The [GEMM](ablate_gemm_shapes.py) and
[attention-body](ablate_attention_shapes.py) sweeps expose compiler launch and
memory-plan discontinuities. The [weight](probe_pi05_weight_quant.py) and
[vision](probe_pi05_vision_patch.py) probes quantify format-only E8M0 scale
sensitivity. The source π₀.₅ patch convolution currently has
`unsupported_semantics`, and Gemma's source softcap and π₀.₅'s source
`cumsum` block full application compilation. Complete layer cycles,
RTL/board latency, model accuracy, and energy have not been measured.
Two complete-shape **diagnostic projection** timings with synthetic admitted
FP8 operands are reported in the
[persistent-Core profile](COMPLETE_PROJECTION_PROFILE.md); they do not fill
those composed-layer gaps.
