# Atlas test coverage and measurement boundaries

The [experiment instructions](../examples/designs/atlas/experiments/compiler/README.md#synthetic-performance-checks) describe how to rebuild the Atlas panels. There are three different counts here. A source probe checks the frontend. A numerical case checks a mapping and its reference. A graded program runs a selected placement through an OOT compiler. Several programs can come from one source and one program can launch multiple images.

## Cross-target comparison

The preparation and discovery examples from notebooks 02 and 04 ran on an isolated export of `refactor/incremental-migration` at `1f0e21cce`. This gives all three designs the same testgen revision. The table separates the registry, numerical generator, and a common shape sweep. Rows overlap and should never be added.

| Check | Gemmini | Atlas | MX-Gemmini |
| --- | --- | --- | --- |
| Source registry, checked / attempted | 33/38, INT8 | 12/16, FP32 | 18/24, FP32 |
| Distinct ATen overloads with a checked source | 13, including 11 matched by the target | 4 | 4 |
| Remaining source probes | 2 frontend refusals, 3 opaque | 2 CPU refusals, 2 opaque | 3 CPU refusals, 3 opaque |
| Numerical checks from declared mappings | 5 integer policies | 28 MXU0 and 4 MXU1 programs | 26 projection, 27 FP4 and 27 FP6 LUT programs |
| Numerical programs with target dispatches and a final interface check | 5/5 | 32/32 | 80/80 |
| Matmul tile, M×K×N | 16×16×16 | 32×32×32 on both units | 16×32×16 projection and 32×32×32 FP4/FP6 |
| Common logical matmul sweep, exact CPU replay | 37/37 | 39/40 | 37/38 projection, 39/40 FP4/FP6 geometry |
| Logical shapes by category, one axis / joint / aligned | 27 / 9 / 1 | 30 / 9 / 1 | 28 / 9 / 1 projection, 30 / 9 / 1 FP4/FP6 |
| Joint tail, M×K×N | 17×18×19 | 33×34×35 | 17×34×19 projection, 33×34×35 FP4/FP6 |
| Distinct padded grids per geometry | 8 | 8 | 8 |
| Examples prepared by the corpus | Attention and INT8 ResNet-50 sections | Matmul with ReLU and add fan-out, attention | Query projection for seven workload declarations |
| PyTorch sections with a final interface check | 13/13 | 3/3 | 26/26 |
| Sections with at least one target dispatch | 11 | 0 | 0 |
| Timing path in the upstream study configurations | Dense panel on Annotated Spike | Placed image on strict Penguin | RV64 ELF on timed Spike, profile per case |

The FP32 sections in this revision still execute on the host. The separate numerical cases bind the target arithmetic before lowering. These counts describe generated inputs and interface checks. Only the Atlas experiment below measured device execution.

Gemmini binds separate functional and timing panels. Atlas and MX-Gemmini each bind a development panel, a qualification panel and corresponding baselines. Those saved panels are study inputs. The common sweep above compares generated coverage and does not claim that the three upstream studies use the same timing cases.

The registry starts with 207 functional schemas. Gemmini matches `_int_mm`, `addmm`, `baddbmm`, `bmm`, both `conv2d` overloads, `convolution`, `linalg_matmul`, `linalg_multi_dot`, `matmul` and `mm`. The checked `dot` and `mv` probes are outside those matches. Floating probes check `bmm`, `linalg_matmul`, `matmul` and `mm`. A successful FP32 conversion alone says nothing about quantization, offload, or accelerator cycles.

The numerical row uses `emit_quantization` with two calibration samples and the logical tiles from `virtual_tile_signatures`. Gemmini varies observer, bit width and output columns. Atlas varies in-tile shapes, shared weights and MXU1 depth (1, 32, 33, 64). MX-Gemmini also exercises 46 host element and scale checks. The FP6 CPU interface has no independent logical TorchAO shadow in this run.

For the common sweep, generate `shape_probes(tile, tile)`, include the aligned shape and `(M+1,K+2,N+3)`, and deduplicate logical shapes per geometry. Run `aten.matmul.default` through the integer registry or `float_registry`. Compare the eager result bitwise with converted CPU execution. At K=1 PyTorch eager execution produced negative zero where the integer reference produced positive zero (12 words at width 16, 40 at width 32). The upstream probe stopped before conversion. A separate replay of the converted programs matched the positive zeros. All other words matched. The discrepancies count as bitwise failures above. The quantized Atlas sweep below has its own exact BF16 gate.

To reproduce the upstream corpus with the pinned frontend, use model2MLIR `1a5a7b6`, atlas-mlir `3bd22ee`, mx-gemmini-mlir `78b9265` and mxquant `47f6ba3` in the upstream environment.

```sh
python -m m2m.cli capture "$M2/workloads/resnet50_v1_5" --format int8 --keep-exports --out "$tmp/resnet"
merlin design corpus "$tmp/corpus" "$tmp/resnet" --selection examples/workloads.toml --mxq "$MXQ"
for target in atlas mx_gemmini; do
  python -m merlin.testgen.support.float_registry "examples/designs/$target/spec" "$tmp/$target"
done
```

Inspect `summary.json`, `registry/operators/support.json` and both `registry.json` files. Repeating corpus preparation in another output directory produced the same cache record. The upstream integer and floating registries differ from the older `design support` command on the Atlas branch.

## Atlas on this branch

With the generated frontend and the reviewed numerical provider, `design capsules` emitted **30 entries with PyTorch exports** and five proof certificates. The generated tests reported 87 passes and six skips for unavailable application, integer and convolution cases.

| Source or contract | Entries | What the reference checks |
| --- | ---: | --- |
| FP32 products | 6 | Rank two `mm`, `matmul`, `linalg_matmul` and rank three `bmm`, `matmul`, `linalg_matmul`. These check frontend conversion only. |
| Ordered MXU0 | 15 | Typed operands, accumulation order, fan-out, shared inputs and supported readouts |
| Standalone VPU | 4 | `aten.add.Tensor`, `aten.sub.Tensor`, `aten.mul.Tensor` and `aten.relu.default` on BF16 inputs |
| Row packing | 2 | Two products sharing one weight on each MXU |
| MXU1 reduction | 2 | K=32 and K=63, including the rounded continuation and restored scale |
| MXU0 encoding | 1 | Quantization boundary against the independent encoder |

Replaying every enumerated combination on the 15 ordered sources reproduced the goldens for all 136 covers. Of these, 59 assigned every site to Atlas and 77 included host operations. This is interpreter coverage. The device experiment below times only selected programs.

The comparable support command on this branch met 17/17 Gemmini obligations with 22/23 checked probes. Its older MX-Gemmini spec has no projection generator here. Use the upstream revision for the three-way comparison.

### Connected attention and input reuse

The [`tile_vpu` experiment](../examples/designs/atlas/experiments/compiler/README.md#host-and-device-timing-for-placed-programs) used frozen generated compiler `8253346457d2` and model2MLIR `f19f492`. The original author round failed to import xDSL. Replaying the unchanged compiler with xDSL 0.72.0 gave exact results on **98 programs** in strict Penguin and AtlasCore. Development and qualification each had 20, held out had 8, the shape sweep had 40 and the workload panel had 10. Those placements took 111 image launches per replay. A second preparation reused all five input panels. Compiler and simulator results were recomputed.

The staged performance grader measured two copies of the same compiler at exactly 1.00× on all six Penguin and four SoC probes. Applying the 1.02× confirmation rule rejected that result. The agent feedback contained all four host timing breakdowns and no held-out measurements.

Five attention heads survived selected-plan replay through `merlin oot lower` with identical interfaces. The SmolVLA head (50 queries, 163 keys, width 64) has 48 matrix tiles and 16 scale dispatches. Its expanded normalization runs on the VPU inside the same image. The final head matched the quantized reference exactly. Against FP32 its cosine similarity was 0.999843 and relative L2 error was 0.01785. These describe one head. Whole-model accuracy still needs evaluation.

Initially, only an explicit ordered plan passed intake for the mixed FP8/BF16 inputs. With automatic intake and outlining, 31 programs reproduced their saved interfaces, including five connected heads. Two preparations gave identical receipts for all five input panels. The development and qualification attention cases now use two queries with shared K, V and mask. They require 16 matrix tiles, eight scale dispatches and four softmax panels in one launch. The development image took 4,400 AtlasCore cycles. See [live graph replay](#live-graph-replay) for the test beyond these capsules.

For product, bias and ReLU, the four covers had 3, 1, 2 and 2 logical dispatches. With one image per dispatch they took 1,363, 599, 946 and 1,016 AtlasCore cycles. With `--single-image` they all emitted the same 41 instructions (`886b613c15bb`) and took 599 AtlasCore cycles. In this example the launch boundary accounts for the difference.

#### Matched Shuttle and Atlas calls

The [automatic placement plan](atlas-dispatch-design.md#automatic-placement-and-host-timing) describes how to repeat this comparison from a live graph.

For each pair of projections, we compared the grouped call with two slices of its exported PyTorch graph, one per output column group or sibling product. Both used the same compiler, [host driver](../examples/designs/atlas/experiments/compiler/grader/host.c), numerical policy, input bytes, resident operand policy and expected outputs. The split control preserved the full reduction and every output, including tails. We chose the cuts for this diagnostic. Automatic dispatch search did not choose them.

| Sample | Separate warm cycles | Grouped warm cycles | Speedup |
| --- | ---: | ---: | ---: |
| Synthetic shared activation | 73,066 | 46,902 | 1.56× |
| ResNet-50 im2col, K=2304 | 553,778 | 516,514 | 1.07× |
| SmolVLA denoising, sibling products, K=720 | 187,166 | 113,537 | 1.65× |
| SmolVLA denoising, column tail, K=2048 | 494,882 | 292,210 | 1.69× |
| SmolVLA prefix, two row and two column tiles, K=3072 | 1,381,976 | 831,079 | 1.66× |
| SmolVLA attention, same connected head in both | 213,103 | 213,103 | 1.00× |
| **Sum of the four SmolVLA samples** | **2,277,127** | **1,449,929** | **1.57×** |

Both SmolVLA columns contain 630 logical dispatches and 16,225,024 useful MACs (19,857,408 issued). Seven physical launches became four. Live data staged by Shuttle fell from 628,736 to 343,040 bytes. Staging saved 746,906 of the 827,198 cycles. It still took 62.3% of the grouped time. Repeated device DMA reads in the prefix alone accounted for 137,216 bytes.

In the ResNet-50 sample the shared operand was already resident. Shuttle staged 147,456 live bytes in both cases. Grouping reduced device DMA reads from 299,008 to 223,232 bytes. Atlas was active for 21.0% of the separate calls and 16.7% of the faster grouped call. Rank alternatives by total cycles on equal work.

The second call includes input staging, upload, launch through completion and readback. With setup and the first call instead, the totals were 5,871,594 and 4,018,509 cycles (1.46×). Host operations between samples are excluded. Use these numbers for the grouping comparison only.

The source counts below matched an independent sum over the saved PyTorch exports, using one invocation of each captured phase. They include linear, convolution and attention products, counting both products in scaled dot product attention. The sampled fraction describes test size. It cannot tell us what fraction of a full model would run on Atlas.

| Workload | Sampled MACs | Source MACs | Sampled fraction |
| --- | ---: | ---: | ---: |
| SmolVLA | 16,225,024 | 131,131,407,872 | 0.0124% |
| TinyLlama | 15,171,584 | 35,331,833,856 | 0.0429% |
| ResNet-50 | 9,879,552 | 4,089,184,256 | 0.2416% |

These runs used EE290SimConfig with `mm_magic`. The local simulator (`9c915f250915`) matched the declared FIRRTL hash but differed from the published executable. A passive Verilator monitor (`23a1da2c52cf`) counted Atlas execution from launch to halt, including DMA and stalls. This interval overlaps Shuttle polling. It fell from 402,736 to 341,888 cycles while its share of the warm total rose from 17.7% to 23.6%. The uninstrumented simulator reproduced all four phase counts on the SmolVLA head and the synthetic shared activation. These are diagnostic measurements and carry no promotion score.

### Live graph replay

We kept generated compiler `8253346457d2` fixed and used the [phase evaluator](../examples/designs/atlas/experiments/compiler/README.md#host-and-device-timing-for-placed-programs) with `tile_vpu`. Each call ran in strict Penguin and AtlasCore. Device results fed subsequent operations. All live outputs had to match the original quantized graph exactly. Relative L2 error and cosine similarity against FP32 were measured separately. The evaluator times device work only. PyTorch executes the remaining host graph.

One `flow_denoise` call from `lerobot/smolvla_base` at `5e8d12a6e297` placed all 116 linear projections, 32 attention products and 16 softmax sites. The latter span 240 attention heads. All choices below keep 223,040 logical dispatches, 5,306,355,200 useful MACs and 6,948,519,936 issued MACs. Merlin selected the tiles automatically. We varied the allowed image boundaries explicitly.

| Image grouping | Launches | Device DMA read bytes | AtlasCore cycles | Penguin cycles |
| --- | ---: | ---: | ---: | ---: |
| Separate | 356 | 156,514,304 | 13,339,475 | 127,355,709 |
| Share repeated K and V | 196 | 150,616,064 | 13,101,675 | 123,187,629 |
| Also group adjacent projections | 180 | 149,862,400 | 13,041,243 | 122,618,613 |

All 196 grouped calls also reproduced the inputs, expected bytes and device readbacks of an independent replay. The last plan reused 12 compiled images. With calibration fixed at seed 47, evaluating seed 73 changed all 180 input frames and none of the binaries. The denoising result had relative error 0.00574 and cosine 0.999984 on calibration, then 0.00587 and 0.999983 on evaluation. This covers one denoising call with a captured cache. It excludes prefix encoding, repeated denoising and policy accuracy.

On `prefix_encode`, Merlin outlined 186 projections and all 28 attention sites, including 12 vision sites with boolean SDPA. This represents 125,221,072,896 of 125,825,052,672 source product MACs before compilation. The input convolution remains on the host. The frozen compiler could run 32 queries with 480 keys but ran out of matrix registers with 512 and 1,024 keys. One complete 1,024 × 1,024 vision head would also exceed the frame budget. Recognition does not establish execution.

The optional `--long-attention` probe isolates the register problem with one query tile. It fit in 206,848 bytes, with 128 matrix tiles and 34 scale dispatches. The original 20 programs on each of development and qualification still passed both simulators. The new program failed compilation on each. A future compiler must keep the complete row reduction and arrange live scores and temporaries within the hardware limits.

#### Choosing launch boundaries on Shuttle

With [`placed.py --compare --soc`](../examples/designs/atlas/experiments/compiler/README.md), Merlin compared complete plans for two sibling products in one host invocation. The same 16 logical dispatches produced two outputs in each case. Each trial started from reset, checked both calls and copied each result before another image could overwrite it. These measurements use the diagnostic simulator above with packed inputs.

| Development case | Warm cycles, split → grouped | Setup plus first call, split → grouped | Live bytes staged, split → grouped |
| --- | ---: | ---: | ---: |
| Shared activation | 96,924 → 46,306 | 160,314 → 141,385 | 24,576 → 8,192 |
| Shared weight with a tail | 117,974 → 66,497 | 180,387 → 161,301 | 32,768 → 16,384 |

Both confirmation pairs reproduced the cycle counts and selected one image. The split images assigned different arguments to the same addresses. Grouping let Shuttle keep 16,384 and 8,192 bytes of weights resident respectively. Device DMA reads fell from 32,768 to 24,576 bytes in both cases. The gain includes reuse at both levels.

We also held grouping fixed at one image and compared compilers with a separate [linked driver](../src/merlin/runtime/static.py). The handwritten control used the Atlas importer at `9aa17af235ae` and `--atlas-compile` at `ae8581f850a7`. We matched the selected interface, input frames, output bytes, addresses and host copy policy. Warm cycles for handwritten versus generated were 59,311 versus 52,127 for the shared activation and 70,476 versus 67,289 for the shared weight. Both pairs repeated exactly. Compare only within each pair. The handwritten importer did not accept the connected attention interface, so these two products cannot establish a SmolVLA speedup over atlas-mlir.

#### Where the host time goes

The same diagnostic SoC setup as above ran a linked slice with one V projection, a cache append, a complete 50 × 163 attention head and 32 columns of its output projection. The other heads and rotated Q and K came from the capture. We changed the live input for the second call and checked every device boundary. Both choices executed 222 logical dispatches and 4,883,200 useful MACs. The slice includes the host conversion between products.

| External values | Separate warm cycles (7 launches) | Grouped warm cycles (3 launches) | Reduction |
| --- | ---: | ---: | ---: |
| Already packed | 1,787,143 | 1,556,556 | 12.9% |
| Live FP32 | 6,468,013 | 6,243,506 | 3.5% |

With live FP32, staging fell from 624,835 to 473,088 cycles. Host work outside staging, upload, waiting and readback still took 5,525,137 cycles in the grouped case. Atlas was active for 109,295 cycles, down from 164,837. Active time overlaps the host wait. The packed input experiment omits real work and cannot stand in for end-to-end timing.

#### Transfer checks

A TinyLlama decoder block produced seven exact live outputs in both prefill and decode. All 45 images sent to the device matched byte for byte across the two runs and every input frame changed. Both took 4,599,558 AtlasCore cycles. Useful work was 99.80% of issued MACs for 32 prompt tokens and 3.12% for one decode token. Padding can dominate even when all products are placed.

ResNet-50 `forward` matched its quantized reference with only the final linear on Atlas. Its 2,048,000 useful MACs out of 4,089,184,256 exclude the 53 host convolutions. Passing that output check demonstrates little offload.

### Frozen compiler replay

This earlier [performance kit](../examples/designs/atlas/experiments/compiler/README.md#synthetic-performance-checks) used five panels. Each program below pairs a source with a selected placement. The panels reuse sources across placements. Their counts are independent of the standalone capsule count.

| Panel | Exact programs on both simulators | Physical launches |
| --- | ---: | ---: |
| Development | 17/17 | 23 |
| Private qualification | 17/17 | 23 |
| Held out, including four VPU boundaries | 7/7 | 8 |
| Shape sweep | 40/40 | 40 |
| Workload windows | 12/12 | 12 |
| **Total** | **93/93** | **106** |

The first generated compiler passed strict Penguin but failed AtlasCore's register hazard check. With that failure exposed to the author, the next generated version (`7192e1db0b71`) passed both. All rows above use this frozen version without manual edits. A CUDA reference checked 188,416 BF16 words from 68 source bundles used by 72 images, plus 34,816 words from the other 34 launches. The TinyLlama, ResNet-50 and SmolVLA rows are selected windows. These measurements exclude the host.

| Selected operations | Logical regions | Launches | Instructions | Penguin cycles | AtlasCore cycles |
| --- | ---: | ---: | ---: | ---: | ---: |
| Product, bias, ReLU as separate steps | 3 | 3 | 98 | 10,888 | 1,307 |
| Fused product + bias + ReLU | 1 | 1 | 48 | 4,688 | 640 |
| Product followed by scale or subtraction | 2 | 2 | 71 | 7,771 | 925 |
| Fused product + scale or subtraction | 1 | 1 | 46 | 4,621 | 571 |

The bounded and exhaustive comparisons chose the same five plans on each split. Replaying all ten selections reproduced the exact `merlin_iface` files. All eight ordered covers qualified on each split. The bounded search reduced repeat timing from 48 to 36 executions across the three ordered chains by skipping two strictly slower cuts of the three-operation chain. Both retention comparisons use two logical tiles in **one launch**. Penguin tied on weight reuse (5,088 cycles) and partial reuse (4,621), so Merlin kept the baselines. AtlasCore favored retention in both cases (682 to 647 and 584 to 543 cycles).

Cold preparation took 428 seconds on this machine. Reusing the cache took 30 seconds and reproduced all 1,591 prepared files, including 79 bundles, 100 plans and 93 interfaces. Rebinding the simulator preserved the prepared inputs. Modifying an export, plan or interface in each of the five panels triggered 15 rejections. Filesystem checksum failures affected large PyTorch exports during earlier independent cold preparations. The state checks rejected inconsistent builds. See [source verification](#source-verification) before using these results.

### Single-image control

The earlier comparison changes two things together. Splitting the operations also forces an intermediate store and reload at each launch boundary. To hold launches fixed, run the [placed grader](../examples/designs/atlas/experiments/compiler/README.md#generate-a-compiler-for-selected-atlas-dispatches) with `--compare --single-image`. It passes adjacent dispatches with private intermediate results to the same compiler in one entry function. The input IR retains each logical dispatch and BF16 commit.

| Ordered chain | Legal device covers per split | Launches per cover | Instructions | Penguin cycles | AtlasCore cycles | Image SHA-256 prefix |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Product + bias + ReLU | 4 | 1 | 48 | 4,688 | 640 | `227644a2572e` |
| Product + scale | 2 | 1 | 46 | 4,621 | 571 | `09d61063881f` |
| Product + subtraction | 2 | 1 | 46 | 4,621 | 571 | `fe20ea089f37` |

All cuts of each chain produced byte-identical instructions on both development and qualification inputs. The three-region product, bias and ReLU went from 14 KiB to 6 KiB of device DMA when grouped. With one launch, changing the logical cuts saved zero cycles on this compiler. Each panel required 17 launches instead of 23. The unchanged performance groups exclude these diagnostic alternatives.

Sharing one image invalidates additive region timings. The grader checks the combined ABI, instruction memory, re-encoded ISA, issued stages and DMA completion, then compares the guarded final frame on Penguin and AtlasCore. Internal values stay on device. These comparisons time every cut, keep the baseline on ties and give the e-graph no pruning credit. The control covers straight-line private chains only. Grouping bound tiles across full models is separate work.

As a separate compile-only limit check, repeat the MXU1 reduction with two fresh FP8 inputs per step, each step consuming the previous BF16 result by SSA, without a retention hint. This compiler emitted 131,020 bytes for 1,723 steps and refused 1,724 steps at the 131,072-byte instruction memory limit. The cutoff depends on the generated schedule. It is unsafe to treat a tile count as a general image budget.

Register pressure also depends on the order within an image. A second compile-only check used independent pairs of MXU1 steps, with four fresh FP8 inputs and one BF16 output per pair. At 30 pairs both orders compiled. At 31 pairs, issuing every first step before any second step exceeded the compiler's matrix register budget. Keeping each producer next to its consumer passed the schedule and DMA checks in 6,164 bytes. Both orders have the same operations, inputs and outputs. A sum of per-region costs cannot distinguish them.

### Earlier 77-program control

The remaining measurements below use an earlier compiler and panel selection.

The performance experiment used model2MLIR `f19f492` and the generated OOT frontend. The local MXU1 numerical provider used the unchanged `atlas_mlir_native.mxu1_capture` implementation and a quantization manifest generated for this branch's spec. The newer atlas-mlir checkout ships a different design digest. Only the numerical provider was used. The reference source files from atlas-torchao `eea3faee` matched the file hashes pinned at `6400f125`.

| Atlas panel | Exact programs | Physical launches | Role |
| --- | ---: | ---: | --- |
| Development | 11/11 | 15 | Public inputs, five scored groups |
| Qualification | 11/11 | 15 | Same placements, independent operands |
| Held out | 3/3 | 4 | Two unseen grids and a dependent matrix/vector chain |
| Shape sweep | 40/40 | 40 | All logical tails, eight timing groups |
| Workload windows | 12/12 | 12 | Ten groups from three pretrained captures |
| **Total** | **77/77** | **86** | Strict Penguin and AtlasCore RTL |

The same frozen generated compiler (`7240692d24ac`) graded every panel. No author or optimization rounds were run. A separate CUDA replay on an RTX 5070 checked 204,800 BF16 words across 200 output tiles. It used atlas-torchao for the two matrix units, plus BF16 bias truncation and ReLU for the composed regions. It checked 66 source bundles used by 68 placements and 18 dispatch outputs from nine other programs. The retained and separate placements use the same weight data. CUDA supplied no timing numbers.

The five splits contained 73 logical PyTorch exports. Repeated placements share a source. The held-out chain has one compiled region, two invocations and two launches. With fixed captures, seed, shared scheduler and no RTL build, preparing all five splits took **418.7 seconds cold and 28.4 seconds warm** (14.7×). This is one successful matched pair with exact state and operand checks. It measures preparation only.

All 218 saved PyTorch exports, 69 bundles, 77 selected cases, public artifacts and five sealed panel hashes matched on the hit. A separate cold build produced byte-identical exports and selected inputs. SmolVLA prefix replay statistics varied slightly within the FP32 policy, so keep the checked panels together for comparisons. Modifying a copy of the source export, placement or interface in each split triggered all 15 expected rejections. Enabling RTL changed the pinned cycle-accurate simulator evidence and preserved all 77 selected cases.

### Frozen shape sweep

Following the measurement convention in Figure 12, hold the compiler and two axes fixed and change one dimension at a time. Here the fixed axes are 32. This is a tile-boundary sweep. The Gemmini figure uses different shapes and also includes convolution and attention. Each entry reports **AtlasCore cycles / nominal MXU1 utilization** with the same compiler. The FIRRTL has 32 inner-product lanes each containing 32 FP8 multipliers. Compute utilization as `100 × M × K × N / (1,024 × AtlasCore cycles)`. This counts useful work on MXU1 only. It excludes padded MACs and differs from the time Penguin marks the unit busy.

| Vary one axis | 31 | 32 | 33 | 63 | 64 | 65 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M | 428 / 7.24% | 428 / 7.48% | 592 / 5.57% | 592 / 10.64% | 592 / 10.81% | 725 / 8.97% |
| K | 428 / 7.24% | 428 / 7.48% | 540 / 6.11% | 540 / 11.67% | 540 / 11.85% | 652 / 9.97% |
| N | 428 / 7.24% | 428 / 7.48% | 627 / 5.26% | 627 / 10.05% | 627 / 10.21% | 774 / 8.40% |

Changing N from 32 to 33 raised cycles by 46.5%. The compiler now writes two full BF16 output tiles. Moving from K=32 to K=33 raised cycles by 26.2% and retained a single output tile. All cases used one device launch.

### Workload coverage

| FP32 parent | Selected windows | Programs | Groups | Device tiles |
| --- | --- | ---: | ---: | ---: |
| TinyLlama, 22 layers | Prefill attention, shared-input prefill and decode projections, K=6224 projection | 5 | 4 | 459 |
| ResNet-50 v1.5 | Two im2col products, 256×2304×196 and 512×4608×49 | 2 | 2 | 216 |
| SmolVLA | K=3072 prefix projection, denoising projections and one attention head | 5 | 4 | 350 |

The planner found 16 candidate groups in TinyLlama, 21 in ResNet-50 and 28 in SmolVLA. All declared performance obligations were covered by the ten selected groups. The sampler selects live reduction lanes and skips occurrences that would time only padding. The 12 programs exercise 1,025 tiles. Windows keep the complete K dimension and use scales from the parent operands. The two attention products share one timing group. Scaling, masking and softmax are computed during preparation. These measurements cover selected contractions only. Full-model host work, accuracy and latency remain unmeasured.

### Source verification

Successful replays checked all 1,737 parameters, buffers and constants across six phases. All 13 outputs matched the saved PyTorch references bit for bit. Merlin’s CPU interpreter also passed its FP32 tolerance. A separate CUDA replay with TF32 disabled checked the same six exports twice on an RTX 5070. Repeated CUDA outputs were bit-identical. Six of the 13 matched CPU storage exactly and all met the FP32 policy, with a maximum relative L2 error of 1.49 × 10⁻⁶.

**Revalidate on a known-good machine before publication.** This workstation logged two filesystem checksum errors during preparation. Subsequent independent reads matched all 30 file hashes, including direct reads of the four largest TinyLlama files. Five of twelve repeated TinyLlama loads nevertheless yielded individual weights different from the captured safetensors. One SmolVLA CUDA setup also failed the state check. The underlying cause is unresolved. A separate cold build passed the parent FP32 tolerance while 549 FP8 activation bytes differed at the shared input of TinyLlama layer 14’s two prefill projections. Four fresh replays reproduced the graded kit exactly. That inconsistent build was excluded. Preparation now replays the selected operands bit for bit in addition to checking the saved state and outputs before publishing a split. Every result here is diagnostic.

## Host measurement

The full-chip replay matched all 77 programs and 86 launches to the graded input, expected frame and instruction image by hash. Each intermediate was checked and forwarded to the next launch. The local `EE290SimConfig` build used bringup-chipyard `245f2a9`, atlas-npu `eee27e2`, Verilator 5.022 and `mm_magic`. Every final BF16 result and guard passed. A corrupted reference failed the check. These four rows use identical private inputs for matmul + bias + ReLU.

| Selected regions | Launches | Penguin cycles | SoC stage | IMEM | Launch through halt | Readback | Sum of timed windows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Split | 3 | 11,201 | 32,623 | 2,420 | 9,468 | 19,017 | 63,528 |
| Fully fused | 1 | 4,948 | 13,203 | 1,072 | 3,884 | 4,481 | 22,640 |
| (Matmul + bias) → ReLU | 2 | 8,075 | 21,559 | 1,767 | 6,581 | 12,667 | 42,574 |
| Matmul → (bias + ReLU) | 2 | 8,074 | 21,115 | 1,716 | 6,823 | 12,719 | 42,373 |

Penguin models device DMA. The SoC columns use host `rdcycle`. Staging includes resetting the device and copying the entire prepared DRAM frame, including guards and padding. IMEM is program upload. Launch through halt includes device DMA, host polling and synchronization. Readback copies the outputs. The sum excludes packing, reference checks and other CPU operations. Checks between launches can affect cache state. Neither the full-frame copy policy nor the idealized memory model represents a deployed application.

The qualified Penguin comparison chose the fused cover. Across those four choices the same winner took 22,640 cycles on the full SoC with `mm_magic`. For the separate shared-weight comparison, Penguin preferred two weight loads (5,298 versus 5,324 cycles). The local SoC totals slightly favored reuse (31,628 versus 32,038). Both versions used one launch. The difference was one cycle with DRAMSim2. This small margin does not establish a general benefit from either weight policy.

To check sensitivity, the same seven RISC-V executables ran again with Chipyard’s `+dramsim` option and the bundled Micron DDR3 parameters. All final frames matched. The four placement totals were 81,943 (split), 31,301 (fused), 56,513 (matmul + bias first) and 56,655 (bias + ReLU last). DRAMSim2 warned about requests unaligned to its 64-byte transaction size. These inputs have no calibration to board memory. A different memory model changes the estimate substantially even with identical code.

### Scored examples

These sums include only the programs that contribute timing votes. They are useful for checking the boundaries of each measurement. The performance gate compares ratios by group, so a large shape cannot dominate by contributing more cycles. The qualification panel has 11 correctness checks but five timing groups. In the sweep one representative per padded grid contributes timing. Workload rows exclude the CPU bridge. A separate end-to-end check of the sampled bridge appears below.

| Selection | Groups | Launches | Penguin | AtlasCore | SoC launch through halt | SoC timed sum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qualification | 5 | 5 | 103,685 | 9,009 | 60,417 | 595,382 |
| Held out | 3 | 4 | 111,574 | 10,965 | 64,356 | 637,717 |
| Shape sweep | 8 | 8 | 51,084 | 5,462 | 38,945 | 305,101 |
| TinyLlama windows | 4 | 5 | 604,377 | 46,168 | 315,432 | 3,395,990 |
| ResNet-50 windows | 2 | 2 | 327,820 | 24,824 | 170,044 | 2,102,136 |
| SmolVLA windows | 4 | 5 | 424,983 | 33,729 | 225,936 | 2,558,851 |

Each timing column represents a separate observation in cycles. AtlasCore uses a standalone RTL harness. The SoC uses a RISC-V driver and `mm_magic`. Launch through halt is already included in the SoC timed sum. The columns cannot be added or used as a compiler speedup comparison. Running the same frozen backend on both sides of the performance gate yielded 1.0000× on all five qualification groups in Penguin and AtlasCore. The 1.02× promotion check correctly rejected it.

### Host replay environment

The local simulator matched the published FIRRTL digest but had a different executable hash. These are diagnostic measurements outside the scored harness. Spike independently executed the RISC-V staging code. Spike has no Atlas device model here and supplies no timing data.

For a host-only check, notebook 08’s `run_host_session` on the upstream export generated a separate RISC-V ELF for `session-int8`. Two encodes, two recurrent steps and one head produced the same eight FP32 outputs on Spike and Shuttle. Shuttle reported 21,795 cycles for the session. Spike’s 15,103 counter ticks are a functional instruction count. On the Atlas branch, `run_oot_session` compiled a separate FP32 convolution fixture. Spike and Shuttle agreed bit for bit, with a maximum absolute error of 1.49 × 10⁻⁸ against the capture. Shuttle counted 86,660 cycles. These fixtures exercise host instructions only. The local link profile includes upstream `src/merlin/runtime/rv64_libc.c` for the allocator.

### How much does the host copy policy matter?

Across the 12 guarded workload windows above, staging took 6,911,528 of 8,056,977 cycles (85.8%). That includes copying padding and guards. A second diagnostic driver tested eight programs with three policies. Each row below uses byte-identical RISC-V executable code, Atlas instructions and expected results across all three policies. The data section controls the mode and which inputs are already in memory. Both copying modes started with poisoned input slots. All 24 output and guard checks passed.

| Program | Frame / input bytes | Copy full frame | Copy inputs only | Inputs resident |
| --- | ---: | ---: | ---: | ---: |
| Fused matmul + bias + ReLU | 8,256 / 4,096 | 23,428 | 18,473 | 8,301 |
| Reduction | 137,280 / 67,584 | 275,782 | 190,275 | 41,495 |
| Shared weight, retained | 10,304 / 3,072 | 32,908 | 20,325 | 12,966 |
| Shared weight, reloaded | 10,304 / 3,072 | 31,766 | 19,832 | 12,744 |
| TinyLlama prefill scores | 16,448 / 6,144 | 42,917 | 28,600 | 14,589 |
| TinyLlama decode projection | 397,376 / 196,608 | 817,412 | 587,741 | 116,022 |
| ResNet-50 im2col, K=2304 | 297,024 / 147,456 | 650,041 | 426,642 | 83,448 |
| SmolVLA denoising, K=720 | 145,472 / 70,656 | 324,061 | 211,022 | 48,847 |

All three columns include reset, instruction upload, device DMA, launch, polling and readback under `mm_magic`. Compare columns within a row. The driver differs from the four-cover experiment. For any comparison with handwritten Atlas, use the same driver, memory model and input placement on both sides. Report device cycles and host-inclusive windows separately.

### Live attention

Two additional runs exercised a real host dependency. The first Atlas launch produces scores. Merlin’s outlined RISC-V operations scale, mask and normalize the scores on Shuttle. A local driver unpacks scores, repacks probabilities and replaces poison bytes in the second launch’s input. The driver checks those bytes and both device frames. Spike also executed the original multi-head CPU regions. For the sampled heads there were zero packed differences in 2,048 TinyLlama and 8,150 SmolVLA values.

| Head and memory model | Stage, upload and readback | Two launches through halt | Unpack | CPU forward | Pack | Timed sum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TinyLlama prefill, 32×64, idealized | 99,603 | 11,427 | 52,996 | 500,255 | 47,596 | 711,877 |
| TinyLlama prefill, 32×64, DDR3 | 122,145 | 22,719 | 53,334 | 534,296 | 50,581 | 783,075 |
| SmolVLA denoising, 50×163, idealized | 379,259 | 32,150 | 221,717 | 2,313,713 | 280,533 | 3,227,372 |
| SmolVLA denoising, 50×163, DDR3 | 462,413 | 62,127 | 233,340 | 2,493,406 | 296,707 | 3,547,993 |

Here the CPU slice runs with a single independent head and a captured mask. These drivers use scalar host lowering, local ABI conversion and guarded copies. The two Penguin image sums were 15,166 and 52,888 device cycles respectively. They exclude the CPU slice. Comparing either sum to host-inclusive latency would conflate the execution model, host work and memory policy.
