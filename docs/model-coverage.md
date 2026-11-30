# Model coverage: what real models contain and what the Gemmini compiler experiment tests

Models are graded as whole programs. Until this change, the Gemmini compiler experiment graded
products. This page lists every operation pattern in ResNet-50, TinyLlama and SmolVLA after
Merlin's frontend `prepare`. For each pattern it says what in the grader exercises it. It also
lists what went wrong with earlier end-to-end Gemmini performance work, and what this change
closes.

## 1. Operation census (after `prepare`)

Sources:
- The inspect data under `out/models/<workload>/int8/inspect/` (`REPORT.md`, `programs/*/02-prepared/model.mlir`). These are captures with model2MLIR `abc23b1f`.
- Merlin's own walk of each prepared program: top-level ops grouped by `prov.family`, `prov.op` and `prov.aten`, with each integer contraction's epilogue chain followed to its next int8 boundary.

Shapes are `M x K x N` for products and NCHW for tensors.

### ResNet-50 v1.5 int8 (batch 1, 224x224; `forward`, 3,377 top-level ops, 163 arguments)

Every convolution reaches the compiler as host layout work around one int8 product:
1. `quantize` (f32 to i8)
2. zero `pad`
3. one strided `extract_slice` pair per kernel tap
4. an NCHW to NHWC `transpose` and a reshape per tap
5. a `concat` of the taps
6. the weight's own layout change: OIHW to OHWI, reshape, `[N, K]` to `[K, N]`, done on every call because weights are arguments
7. the `_int_mm` product

After the product comes a float epilogue:
1. `sitofp`
2. times the activation scale (a full splat)
3. times the per-channel weight scale
4. reshape and NHWC to NCHW `transpose` in f32
5. `+ bias[C,1,1]`
6. the residual add, in 16 places
7. ReLU
8. `quantize` back to i8, or a pool

The census found exactly this chain after every convolution:
- 32 convolutions end at `relu`, then `quantize`.
- 19 end at `add`, `add`, `relu`, then `quantize` or the next add.
- 1 ends at `maxpool`.
- 1 ends at `avgpool`.

| Pattern | Count | Shapes / dtypes |
|---|---:|---|
| conv 1x1, stride 1 | 33 | im2col products 3136x64x64 … 49x2048x512; i8 x i8 to i32 |
| conv 1x1, stride 2 (projection shortcuts of layers 2-4) | 3 | 784x256x512, 196x512x1024, 49x1024x2048 |
| conv 3x3, stride 1 (pad 1) | 13 | 3136x576x64, 784x1152x128, 196x2304x256, 49x4608x512 |
| conv 3x3, stride 2 (pad 1; v1.5 strides the 3x3) | 3 | 784x1152x128, 196x2304x256, 49x4608x512 |
| conv 7x7, stride 2 (pad 3; the stem, C=3) | 1 | 12544x147x64 |
| depthwise / grouped conv | 0 | — |
| fully connected (classifier) | 1 | 1x2048x1000; weights `[1000, 2048]` transposed per call; output f32 logits |
| im2col layout (slices, transposes, reshapes, concat, pad) | 458 / 389 / 725 / 17 / 17 | i8 activations and weights; the 53 output transposes are f32 |
| dequantize epilogue (`sitofp`, 2 `mulf`) | 54 / 108 | i32 to f32, per-tensor activation scale, per-channel weight scale |
| bias add | 54 | f32, `1xCx1x1` broadcast (53), `[N]` (1) |
| **residual add** | **16** | f32, same-shape: 12 identity (skip = the previous block's ReLU output, kept live in f32) + 4 projection (skip = 1x1 conv + bias; strides 1, 2, 2, 2); 1x256x56x56 (3), 1x512x28x28 (4), 1x1024x14x14 (6), 1x2048x7x7 (3) |
| ReLU | 49 | f32 (`cmpf olt` + `select`): 33 inside blocks and stem, 16 after residual adds |
| requantize (`quantize_per_tensor`) | 50 | f32 to i8: `x * (1/s)`, `roundeven`, `+zp`, clamp [-128,127], NaN to 0, `fptosi`; per-tensor scales; zero points 0 |
| max pool 3x3/2, pad 1 | 1 | f32 1x64x112x112 to 56x56, padded with -inf |
| global average pool | 1 | f32 `linalg.reduce` sum over 7x7, then `divf` by 49; 1x2048 |
| flatten / reshape | (in layout) | collapse/expand pairs only |
| softmax, layernorm, GELU, concat of features | 0 | — |

Each bottleneck block (16) holds 3 convolutions (1x1, 3x3, 1x1), plus 1 projection in 4 of them, with their epilogues, the residual add and the final ReLU. Each is about 2.2x10^8 multiply-accumulates, or 3.7x10^8 with a projection.

### TinyLlama int8 (2 layers, seq 8; `forward`, 809 top-level ops)

| Pattern | Count | Shapes / dtypes |
|---|---:|---|
| int8 linear (q, o / k, v / gate, up / down / lm_head) | 15 | 8x2048x2048 (4), 8x2048x256 (4), 8x2048x5632 (4), 8x5632x2048 (2), 8x2048x32000 (1) |
| float batched matmul (QK^T, PV, RoPE frequencies) | 5 | 32x8x64x8, 32x8x8x64 f32 |
| RMSNorm (`pow`, mean `reduce`, `rsqrt`, 2 `mul`) | 5 | f32 1x8x2048 |
| softmax (`amax` reduce, exp, sum, div) | 2 | f32 1x32x8x8 |
| SiLU (`sigmoid` x `mul`) | 2 | f32 1x8x5632 |
| RoPE (`cos`, `sin`, `neg`, slices, concat, mul, add) | 1 table + 4 applications | f32 |
| GQA head expand (4 to 32), causal mask (`iota`, compares, `where`), embedding gather | 16 / 6 / 1 | i64, i1, f32 |
| residual add | 4 | f32 1x8x2048 |
| requantize / dequantize | 9 / 15 | f32 to i8 / i32 to f32 |

### SmolVLA int8 (`denoise_step`, 4,324 top-level ops)

| Pattern | Count | Shapes / dtypes |
|---|---:|---|
| int8 linear (vision, VLM, expert) | 47 | 1024x768x768 (9), 1024x768x3072 (2), 113x960x960 (4), 50x720x2048 (2), 64x12288x960 (1), … |
| patch embedding as im2col | 1 | 256 tap slices of 1x3x32x32 i8 |
| float batched matmul (attention) | 12 | up to 12x1024x64x1024 f32 |
| LayerNorm / RMSNorm | 10 / 10 | f32 |
| softmax | 6 | f32, up to 1x12x1024x1024 |
| GELU (tanh form) / SiLU | 2 / 5 | f32 |
| RoPE, sinusoidal time embedding (f64), `cumsum` (`scf.for`), `bucketize`, `min.dim` | several | f32 / f64 / i64 |
| residual add | 18 (same-shape `add.Tensor`) | f32 |
| requantize / dequantize | 33 / 58 | |

The session captures (prefill/decode, prefix_encode/flow_denoise/action_decode) contain the same patterns.

## 2. What exercised each pattern before this change

The grader's synthetic families (`src/merlin/oot/grading/probe.py`) were:
- `matmul`
- `matmul_bias` (an i32 bias)
- `matmul_chain` (clamp to i8, then a second product)

All are int8 products with their dimensions drawn uniformly up to `--max-dim`. The run.json tiers that use them are:
- `format` and `probe`: structure only.
- `offload` (Spike with no accelerator model): checks that commands are issued.
- `rtl` and `cycle-accurate` (gsim): correctness. The cycle counts reach the agent only at the performance feedback level.
- `rtl-checks`: advisory.

The other paths:
- **`qualify`** (`model` tier) runs only contraction sites, each as a bare `matmul` with the model's operands, and skips sites above 2^21 MACs. In ResNet-50 that leaves only the classifier (1x2048x1000). None of the 53 convolutions runs at its own shape.
- **Whole-phase grading** (`phase.py`) compiles the whole prepared module and checks every output against the bundle. Two tiers use it:
  - `public-phase` grades the frontend fixture: one 3x3 im2col conv (16x27x4), LayerNorm, GELU, mean and ReLU. It has no residual add, no pool, no stride 2, no 1x1 or 7x7 conv.
  - `whole-phase` grades the full model at `cycle-accurate`. A ResNet-50 phase is about 10^9 cycles (history, below), and Verilator runs about 3,000 cycles/s. The tier's 18,000 s limit cannot cover that, so in practice no ResNet-50 phase is ever graded.
- **testgen** (`src/merlin/testgen/`) draws design-derived matrix cases (`matmul/cases.py`), captures workloads (`workload/capture.py`, `workload/materialize.py`), and describes device regions and the residual host work of a prepared program (`support/dispatch.py`). It generates no grader programs. Nothing in it executes non-contraction work.

| ResNet-50 pattern | Correctness tested? | Performance measured? | Tier / fidelity | In the graded kernel, or host code outside it? |
|---|---|---|---|---|
| int8 product (any shape ≤ 24) | yes | yes (synthetic shapes) | `rtl`, `cycle-accurate` / RTL | kernel |
| conv at a real shape (im2col product) | no (only the 1x2048x1000 FC is under 2^21 MACs) | no | `model` / RTL | the product only; the layout work is never compiled |
| im2col layout (pad, strided slices, transposes, concat, weight relayout) | only in `public-phase` (one 3x3 s1 conv, 27-deep) | no | `public-phase` / RTL | host, outside every synthetic kernel |
| stride 2, 1x1 projection, 7x7 stem | no | no | — | — |
| i32 bias | `matmul_bias` (final tiers only) | final only | `probe-final`, `cycle-accurate` | kernel |
| dequantize epilogue (sitofp, act scale, per-channel scale, f32 bias) | only in `public-phase` | no | `public-phase` | host |
| **residual add** | **no** | **no** | — | host (f32, skip tensor kept live) |
| ReLU | only in `public-phase` | no | `public-phase` | host |
| requantize (roundeven, clamp) | `matmul_chain` clamps an i32 to i8 (no scale, no rounding); `public-phase` | no | `rtl` / RTL | kernel boundary / host |
| max pool | no | no | — | host |
| global average pool | no (`public-phase` has a mean over features) | no | — | host |
| FC + f32 logits | `model` (the product only) | the product only | `model` / RTL | the product only |
| whole bottleneck block | no | no | — | — |
| whole model | `whole-phase` (in practice never completes on RTL) | same | `whole-phase` / RTL | everything |

No tier ran a program on a Spike model of Gemmini. `functional` and `cycle-approx` were used only by an author mid-turn. The grader README explains why: Gemmini's Spike model indexes the no-op address form `0xE0007FFF`, which the RTL ignores, so Spike crashes on code that the RTL runs correctly. (Fixed since: both Spike levels now load spike-timing's vendored `libgemmini.so`, which decodes local addresses as the RTL does; see `examples/designs/gemmini/sims/README.md`.)

TinyLlama and SmolVLA: every pattern other than the int8 linear products was untested in the synthetic tiers and untested at model shapes. That covers RMSNorm, LayerNorm, softmax, SiLU, GELU, RoPE, float attention products, gathers, masks and residual adds. Only `whole-phase` covers them.

## 3. History: why per-layer Gemmini wins did not show up end to end

Notation:
- `M@<commit>` is a path in this repository at that commit. `e7df771e8` is the tip of `mlsys27/full-model-optimization`.
- `GM:` is a path in the gemmini-mlir checkout at `42caa6e0`.

### (a) Ops that were not captured, not routed, or not tested

1. **Residual adds, the stem max pool, bias, ReLU and every epilogue stayed on the host CPU.** `M@e7df771e8 examples/gemmini/numerics/QUANTIZATION.md`:
   - L172 lists them under "Float, on host": "stem max pool, ReLU, bias adds, residual-add arithmetic (dequantize, add, ReLU, quantize in f32), all contraction epilogues, logits".
   - L173: "Census: 54/54 contractions on the device. Residual adds are not routed".
   - The 54/54 contraction census (`device_mac_fraction: 1.0`) hid the rest.
2. **Device residual adds were turned off on purpose.** Commit `198104283` ("keep inexact device operand sums on the host"): Gemmini's scaled load computes `round(a*sa/so) + round(b*sb/so)`, not `round((a*sa + b*sb)/so)`. The two differ on about a quarter of the elements.
3. **22 of the 54 groups left raw i32 results for host epilogues.** Those groups are the stem, every expansion and shortcut convolution that feeds a residual add, and the classifier (`M@a40a539ac docs/reference/paper_lowering_stack.md` §9.1). The protocol recipe also says "Residual adds and average pool remain floating host work" (`M@e7df771e8 examples/gemmini/protocol/README.md:160`).
4. **The capsule route captured an f32 program.** The `SY_model_resnet50` capsule has 53 f32 im2col matmuls and live batch-norm, and only the classifier landed on the mesh (`M@e7df771e8 merlin/contract/perf_reference_targets.yaml` ~L171–215).
5. **Residual adds were tested only at toy sizes.** The `G_residual_add_m12n48`, `m17n16`, `m1n48`, `m25n12` and `m9n24` capsules ran on Spike only. None is the size of a ResNet-50 residual add, such as 56x56x256 (`GM:compiler/docs/evidence/latest-milestone-coverage.json`).
6. **The latest compiler is still "conv/matmul to i32" only.** Its full-chain cycles are `UNKNOWN` (`GM:compiler/REPORT.md:19`; `GM:compiler/docs/evidence/final-visible-model-replays.json`). `GM:experiment/full-model-optimization/resnet-contract.json` reports `prepared_not_numerically_qualified` for the stem pool, the stride-2 projection, the residual aliasing and the GAP.

### (b) Spike mispredicting, or approving what hardware rejects

1. **Spike's "cycles" are retired instructions, and its accelerator counters are random.** Two citations in `M@e7df771e8 merlin/contract/counter_trust.yaml`:
   - L30: "Spike … retires one instruction per cycle, so `cycles` equals `instret`".
   - L22–25: the counters use `counter_val[i] += rand() & 0x1ff`.

   A whole ResNet-50 run on Spike reported 668,388,223, which is "a functional count, not a timing result" (`M@a40a539ac paper_lowering_stack.md` §9.1).
2. **Programs that passed Spike failed on the FPGA:**
   - **An unfenced residual add (overwrite, then accumulate).** It failed 4/4 on FireSim. "Spike ran the same ELF with zero wrong elements in every test" (`M@e7df771e8 docs/design/accumulator_load_order.md:48,56`). In the whole model, residual groups 19 and 27 were off by 53 and 46 LSB (L68).
   - **The rotating `LOOP_WS` accumulator base.** A 916,608,833-cycle build "PASSED Spike and FAILED on the FPGA (bad=1000, top1=107)" (`perf_reference_targets.yaml:831`).
   - In the other direction, chipyard's Gemmini Spike model crashed on the no-op address `0xE0007FFF`, which the RTL accepts (`examples/designs/gemmini/experiments/compiler/grader/README.md`). The vendored model that both Spike levels now load decodes it as the RTL does; the unfenced cases above still pass on Spike, because it executes each command at once.
3. **The modeled Spike got direction right and magnitude wrong.** On one GU kernel it predicted −24.5% and FireSim measured −22.6%. FireSim's absolute cycles were about 1.55x the model's (`GM:compiler/REPORT.md:36` against `GM:experiment/later-validation/gu-hardware-ablation/hardware-validation-summary.json`).
   - Same-executable calibration error: median 11.9%, p90 29.3%, maximum 97.7% (`GM:compiler/REPORT.md:61`).
   - The Annotated Spike profile declared here gave median 28% and p95 42% against the RTL. The calibrated model now pinned in `examples/designs/gemmini/sims/cycle-approx.json` gives median 2.7–7% and p95 8.6–16.8% on lineages held out of its fit (789 programs against gsim: median 3.5%, p95 13.0%).
4. **The annotated model had no estimate for exactly the patterns no family covered.** The Annotated Spike investigation (`/work/merlin/tasks/merlin-release-clean-20261105/.tmp/annotated-spike-report/REPORT.md`, section 2, "Historical evidence") reports two things.
   - Where the model gave a number for ResNet-50, it was reasonable: median ratio 0.88 to FireSim and Spearman 0.93–0.97. It still mis-ordered Merlin against Jack on 8 of 53 ResNet layers and 2 of 15 TinyLlama shapes.
   - It had **no estimate for the stem, pooling or residual adds**. Its fallback formula, `commands × 20.7 + fences × 29.3`, priced residual adds at **0.32–0.40× FireSim**.
5. **Plain Spike instruction counts got the ResNet comparison backwards.** They put Merlin/Jack at 0.805, where FireSim measured 2.498. They picked the faster arm on only 16 of 54 layers, and were off by up to 1419× per call on TinyLlama.
   - Sources, as cited by that report: `private/model-study/20261118/spike-vs-firesim/{campaign-model/REPORT.md, FUNCTIONAL-SPIKE.md}` and `rootcause-v1/ROOT-CAUSE.md`.
   - The same report measures today's `spike-timing` against gsim: median error 18.9% and p95 35.6% over 269 programs. Its ranking has Kendall tau 0.62, and every rank error involves the one foreign compiler (refbackend).
   - In the other direction, Spike passes code that lacks its final fence, which the RTL fails. That is why the `rtl-checks` checks `fence_before_return` and `output_store_coverage` should gate (proposal 4 below).
6. **The analytic cost proxy ranked well and estimated badly** (Spearman 0.92 to 0.98; median 43% and worst 105% magnitude error), and the RTL rung's cycle count was never checked against hardware (`M@e7df771e8 merlin/contract/measurement_ladder.yaml` ~L92–106).

### (c) Other reasons per-layer wins did not compose

1. **Host work dominated.** The cited runs are in `M@e7df771e8 perf_reference_targets.yaml:235,270`:
   - q535: 1.32x10^9 cycles with `host_share_lower_bound: 0.93`.
   - q545: `accelerator_busy_fraction: 0.0424`.
   - Two jobs issued byte-identical command streams and still differed by 29%. That localizes the spread to host code.
   - Native `roundeven`/`fptosi` and moving requantization to the device took the model from 1.16x10^9 to 0.92x10^9 cycles.
2. **Open-coding the mesh stream cost 1.80x against the hardware loop sequencer, and residual and mean groups were left out of the plan.** The ratio was 2.11x on convolutions and 1.13x on residual adds (`M@e7df771e8 docs/design/open_coded_nest_costs.md:29–43,120–123`).
3. **The runtime was synchronous:**
   - Every device command was followed by a fence (`M@e7df771e8 docs/design/macro_scheduling.md`).
   - Every call reloaded its weights (`M@a40a539ac paper_lowering_stack.md` §11).
   - Per-layer constant host work ran on every inference.

   The prepared ResNet-50 still re-lays out every weight on every call (section 1).
4. **The timing scope hid host work.** The compute-group number summed only the brackets around the 71 device calls (`perf_reference_targets.yaml`, `program_identities`).
5. **Chunk wins did not compose.** In the TVM comparison, kernels improved 1.48x and ResNet chunks 1.02x, but end to end improved only −0.32%. "Fusion 0 wins 11 chunks yet slows the parent by 2.96%" (`M@029ebbbad examples/gemmini/comparisons/tvm/REPRODUCING_F2_RESULTS.md`).
6. **Held-out wins were on synthetic single kernels**, a geomean of 0.697 (`GM:experiment/full-model-optimization/heldout/summary.json`, which warns "not end-to-end model quality").
7. **The best FireSim breakdown has residual adds at 16.8% of the time.** The full breakdown is 47.3% conv, 35.9% matmul and 16.8% residual add (`GM:experiment/full-model-optimization/measurements/full-models.json`). No grader family measured that 16.8%.

## 4. What this change closes

### New program families (`src/merlin/oot/grading/families.py`)

The new families sit next to `matmul`, `matmul_bias` and `matmul_chain`:
- Any manifest can list them under `accepts`.
- `merlin oot probe/run --families` draws them.
- They use the same seeds, harness and oracle as the product families.

The sampler reads the selected capture and phase aliases from `app.py`. Original ATen sites supply convolution windows, pooling parameters and biased linear rows. A linear layer uses the same weight and bias independently for every leading index, so each row yields a valid one-row FC geometry. Prepared SSA identifies both residual branches, their shared activation, projection stride and channel expansion. Older floating bundles can supply the same observations through their im2col affine maps, OIHW/NCHW shapes, padding, pooling reductions and bias adds. The receipt records source and prepared IR hashes, each matched site or operation, unmatched source overloads where the capture supplied an inventory, and the match conditions. Each occurrence contributes its phase's declared execution count.

`merlin design capsules SPEC --oot OOT --bundle BUNDLE` writes `tests/capsules/family-profile.json` and one bounded MLIR witness per observed geometry in `tests/capsules/families/`. These synthetic int8 programs exercise the selected geometry even when the capture is floating point. Framework and full-workload numerical qualification remain separate. The following commands generate and grade the family tests for an existing OOT compiler.

```sh
export MERLIN_OOT_DESIGN=examples/designs/gemmini/spec
bundle=out/gemmini-experiment/evaluation/resnet50
python examples/compilation/workload_families.py "$MERLIN_OOT_DESIGN" "$bundle" out/family-example
export MERLIN_FAMILY_PROFILE="$PWD/out/family-example/family-profile.json"
merlin oot probe "$OOT" --count 8 --seed 5 --families conv,residual,pool,fc,block
```

The agent's probe and execution graders use the same seeded sampler. A grader may set `MERLIN_FAMILY_BUNDLES` to a path-separated list of admitted bundles or use `MERLIN_FAMILY_PROFILE` for a grader-owned receipt. An existing `MERLIN_QUALIFY_BUNDLE` bound by the design also selects the profile. Within a requested family the sampler draws geometry in proportion to observed execution counts and draws bounded channel and spatial extents. The grader records `generic_coverage` when no observed geometry supplies a requested family. Unselected models and absent geometries contribute zero to reported workload counts.

| Family | What it is | Outputs |
|---|---|---|
| `conv` | one quantized conv layer: pad, im2col slices/transposes/concat, weight relayout, int8 product, dequantize, NCHW, bias, ReLU, requantize; 1x1/3x3/7x7, stride 1/2 | i8 (exact) |
| `residual` | a bottleneck's last 1x1 conv + bias + residual add (identity f32 skip, or a 1x1 projection at stride 1/2) + ReLU | f32 (float policy) and its i8 requantization (exact), the model's two users |
| `pool` | 3x3/2 max pool (f32, -inf pad) or global average pool (reduce + divide), requantized | i8 (exact) |
| `fc` | quantize pooled features, transpose `[N, C]` weights, 1-row product, dequantize, bias | f32 logits (float policy) |
| `block` | a whole bottleneck block (3 convs, epilogues, requantizations, shortcut, add, ReLU) | f32 (float policy) |

Supporting changes:
- **`merlin oot run`** now carries `f32`/`f64` tensors through the `merlin.c` ABI (`float`/`double`):
  - float arguments are seeded standard normal and written as exact hexadecimal literals;
  - float outputs are compared like whole-phase outputs: exact, or within `merlin.verification`'s float policy;
  - integer outputs stay byte-exact.
- **Model blocks (`src/merlin/oot/grading/blocks.py`, `merlin oot qualify --blocks`)** cut each residual block out of a real bundle:
  - Each block is a standalone prepared program at the model's shapes.
  - Its arguments are the block input and every weight, scale and bias it reads, all captured from the model's own evaluation.
  - The cut must reproduce the model's block output bit for bit, or the tool fails.
  - Blocks are graded like any other program. The default fidelity is `cycle-approx`, because a block is about 2x10^8 MACs and RTL would take days (gsim runs about 3.3K cycles/s).
  - Annotated Spike runs about 280K instructions/s on CPU code and 80–150K on accelerator-heavy code (the Annotated Spike report, section 3). A block therefore takes minutes only for a compiler that puts the products on Gemmini (0.1–1.2 instructions per MAC: about 2–15 minutes). A host-only implementation does not finish.
  - On ResNet-50 int8 it finds all 16 blocks with the right shortcut kinds (4 projection, 12 identity).

### Results

Unit tests:
- `tests/unit/oot/test_oot_families.py` checks every family's program against a numpy implementation written from the layer definitions, bit for bit. It also checks draws (seeded, bounded, generic form, every model pattern reached) and the float harness.
- `tests/unit/oot/test_oot_blocks.py` checks block discovery, cutting and capture on a small two-block network, the self-check and the choice.

Integration tests (`tests/integration/oot/test_oot_families_live.py`) use a reference implementation, the host fixture compiler `tests/unit/oot/host_fixture.py`. It lowers the prepared program with upstream MLIR to the Rocket core and uses no accelerator. Results:
- At **`cycle-approx` (Annotated Spike) and `functional` (Spike)**, it passes 2 programs of every family.
- An implementation that subtracts where the program adds fails.
- A real ResNet-50 identity block (1x256x56x56, model operands) passes on functional Spike in 19 s. The host-only implementation retires 2.67x10^9 instructions.
- At `cycle-approx`, the same host-only implementation timed out on both chosen blocks (identity 1x256x56x56 and projection 1x512x28x28) after 3,600 s each. That matches about 280K instructions/s. The cut, the operand capture and the self-check were not the problem.

Spike rejected nothing in these families. The only known Spike-versus-RTL disagreement at the time was the Gemmini no-op address form, which belongs to a compiler's encoding, not to a family; the vendored `libgemmini.so` has since closed it. What remains is Spike's synchronous execution: it cannot see a race such as a missing final fence.

The Gemmini fixture compiler, `tests/unit/oot/gemmini_fixture.py`, passes `matmul` and refuses every new family at compile time. Its code generator reads one product's operand shapes from the signature of `forward`. It has no lowering for im2col layout, float epilogues, residual adds, pools or requantization, and it does not parse a program body. The oracle was not weakened to accommodate it.

### Proposed run.json tier edits (not applied; the configs are being rewritten elsewhere)

The principle: correctness gates stay on the RTL (gsim), performance comes from `cycle-approx`, and the full model's confirmed number comes from FireSim. This follows the recommended tier plan in the Annotated Spike report (section 6).

1. **`rtl` (in-loop, correctness, gsim)**: keep it at 3 programs, and make one of them a model family so the epilogue path meets the RTL every round:
   `--families matmul,matmul_chain,residual --count 3 --max-dim 16`. A small `residual` is a few tens of thousands of host cycles, about 10–30 s on gsim.
2. **New in-loop tier `model-families` (performance, cycle-approx)**:
   `merlin oot run --verdict --fidelity cycle-approx --count 10 --families conv,residual,pool,fc,block --max-dim 32 --timeout 240 --baseline-from-env --sandbox`
   - It takes seconds.
   - Its cycles are the score. A Spike crash on a program the `rtl` tier accepts (the `0xE0007FFF` no-op address) is escalated to gsim, not failed.
   - A program with no estimate is left unscored.
3. **New final tier `model-families-final`**: the same command with `--count 20 --max-dim 48`, on the run's evaluation seed.
4. **`rtl-checks`**: make `fence_before_return` and `output_store_coverage` gate, and the rest stay advisory. Draw the model families as well:
   `--families matmul,matmul_chain,residual,conv`.
   This needs an option in `src/merlin/oot/grading/rtlchecks.py` that gates named checks. It is not implemented here, because that file belongs to other sessions.
5. **New final tier `model-blocks` (cycle-approx)**:
   `merlin oot qualify --blocks --verdict --fidelity cycle-approx --sites 3 --timeout 3600 --sandbox`. It needs `$MERLIN_QUALIFY_BUNDLE` with a current-schema ResNet-50 capture (see below).
6. **`model` and `whole-phase` (final)**: move them off gsim. Use `cycle-approx` for the score, and `fpga-sim` (`run-fpga.json`) for the confirmed full-model number. The final `cycle-accurate` tier stays on gsim at 4 programs, with `residual` added to its families.
7. **Leave `offload` and `offload-final` at the product families.**
   - `pool` contains no product.
   - After ReLU, `residual` and `block` outputs are mostly zero whatever the accelerator did. So "right without the accelerator" no longer means "computed on the host".
8. **`task.md`, and each arm's manifest `accepts`**, must name the new families and their `merlin.c` signatures, which have `float` arguments and outputs.

### What remains

- **Gating rtl-checks.** `fence_before_return` and `output_store_coverage` should gate (proposal 4). `rtl-checks` on the new families was not exercised here, because `MERLIN_RTL_FACTS` does not resolve on this host and the live rtl-checks tests skip.
- **Fidelity of `cycle-approx` on epilogue-heavy code.** At the time no timing profile had passed its accuracy gates (declared: median 28%, p95 42%; measured over 269 programs: median 18.9%, p95 35.6%). The calibrated model since pinned reaches median 3.5% and p95 13.0% over 789 programs against gsim (median 2.7–7%, p95 8.6–16.8% on held-out lineages). Those programs are products; the model families add host float code, pools and residual adds, which the annotated model historically could not price. Validating it on the new families is the next step: the same ELFs run on gsim and, with `fpga-run-elf`, on FireSim.
- **TinyLlama / SmolVLA patterns.** RMSNorm, LayerNorm, softmax, SiLU, GELU, RoPE, float attention products, gathers and masks have no family yet. The same generator (`families.Writer`) and oracle apply. Transformer blocks need a block cutter keyed on the residual add without a ReLU.
- **A full-schema ResNet-50 bundle.** The ResNet-50 int8 capture under `.tmp/m2m-frontend/final` is schema `m2m.bundle.v1`, which Merlin no longer opens. The block measurements above used a copy relabelled to `m2m.bundle`. A fresh capture is needed before `model-blocks` can run in a tier.
- **Weight relayout per call.** The prepared program transposes every weight on every call, because weights are arguments. Constant-folding or hoisting that relayout is compiler work that the new `conv`, `fc` and `block` families now expose and measure.
- **Offload attribution for epilogue families.** `offload` cannot tell host from accelerator once ReLU and requantization follow the product. A per-family check, comparing the outputs with the accumulators zeroed against the expected outputs, would close it.
