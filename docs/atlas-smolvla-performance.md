# Atlas backend generation and SmolVLA

For the subsequent experiment with an unchanged generated compiler, see [live graph replay](atlas-test-coverage.md#live-graph-replay). Its phase totals and Shuttle timings use different scopes from this window study.

This earlier run used SmolVLA windows during optimization. The [current experiment](../examples/designs/atlas/experiments/compiler/README.md#synthetic-performance-checks) uses hardware-sized synthetic kernels and reserves the application for evaluation after compiler selection.

The generated compiler took **40.8% fewer AtlasCore cycles** than optimized atlas-mlir on the same SmolVLA product placements. Both matched the quantized reference on all 20,051 program starts. This compares accelerator work for one synthetic observation. Host processing, chip-level timing and policy accuracy are separate questions.

A clean xDSL starter (`9227081`) produced the lowering in `d8337bf` in one author round. Merlin added reproduction metadata in `7240692` (tags `functional` and `version-1`). All measurements below use that frozen compiler. The author had no handwritten compiler or previous backend in its workspace. This result came from the functional stage, with no subsequent optimization round or manual edits.

## What the agent has to solve

Merlin chooses a plan and sends typed `merlin_iface` SSA operations, including the selected reuse edges, to the compiler. The generated conversions produce Atlas tile and ISA operations, assign registers and banks, manage DMA and issue instructions on a static schedule. The evaluator re-encodes the ISA, checks the ABI and the issued commands, and compares the complete DRAM frame, including untouched inputs and guard bytes, with independent expectations.

The [preparer](../examples/designs/atlas/experiments/compiler/performance.py) and [workload selector](../src/merlin/testgen/workload/study_panel.py) used operation frequency within each captured phase, live shapes, shared operands and RTL-checked storage capacity. The choice of arithmetic and what to prioritize are explicit experiment settings. Each capture had 28 product shape groups. Four groups covered the recurring dense work in both phases, input sharing, a long reduction and connected attention products. The attention group needs two images because scaling, masking and softmax execute on the host. Weighting the denoiser ten times for the full trajectory selected the same four groups on both captures.

Each of the development and qualification splits had **13 checks, 17 physical launches**. Six MXU0 checks cover fusion and weight sharing. Five MXU1 programs determine the performance score. Two extra MXU1 checks exercise bugs found in earlier clean generations, without adding timing weight.

| Additional check | Window M × K × N | Failure it targets |
| --- | --- | --- |
| DMA wrap | 128 × 64 × 288 | The next command-ring slot needs a completion check even if the selected channel is free. |
| Bank capacity | 64 × 12,288 × 32 | A full-depth operand exceeds one 256 KiB bank. Staging space has to be recycled safely. |

The two splits produced byte-identical binaries for all 17 launches with distinct inputs. All 26 selected-plan replays reproduced the handoff. The evaluator rejected 13 stale plans and four substituted weight-sharing images. Additional checks outside the agent loop covered 25 programs across 23 more shape groups, 25 DMA stress programs and 120 replays with varied initial state. Blocking the last shape group let us test a complete 1,024-token vision attention head.

## Device comparison with handwritten Atlas

The [handwritten physical pipeline](https://github.com/ucb-bar/atlas-mlir/blob/ae8581f850a7d6170f4187b8fc056ca119c5808b/docs/compiler-pipeline.md) was `feat/atlas-model-compilation` at `ae8581f8`. Its native entry point takes a different input. For this control only, the [incremental importer](https://github.com/ucb-bar/atlas-mlir/blob/9aa17af235aeb3bce4bea1f409fb608cc9b1e025/tools/compile.py) at `9aa17af2` converted the same placed SSA to Atlas tile and virtual IR. The feature branch then ran the optimized `atlas-opt --atlas-compile` pipeline and `atlas-emit`. We checked the ABI, inputs and expected bytes across both compilers. The generated compiler uses neither tool.

| Scored window | K32 products | Penguin cycles, generated | Penguin cycles, handwritten | AtlasCore cycles, generated | AtlasCore cycles, handwritten |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gate and up projections, shared 18 × 720 input, 32 columns each | 46 | 54,908 | 72,174 | 4,323 | 7,030 |
| Query × key, 50 × 64 × 163 | 24 | 28,968 | 43,793 | 3,042 | 4,492 |
| Probabilities × value, 50 × 163 × 64 | 24 | 23,920 | 32,709 | 2,328 | 3,225 |
| Vision projection, 64 × 768 × 32 | 48 | 57,128 | 57,150 | 4,456 | 5,318 |
| Down projection, 18 × 2,048 × 16 | 64 | 97,808 | 97,824 | 7,484 | 9,403 |
| **Five launches per split** | **206** | **262,732** | **303,650** | **21,633** | **29,468** |

The ratio of total cycles was **1.16× on Penguin** and **1.36× on AtlasCore** in favor of the generated compiler. The geometric mean over the four groups was 1.17× and 1.37× respectively. Each split returned 21 BF16 tiles and retained 185 rounded partials. The generated compiler retired 2,401 instructions against 4,588 and read 309 KiB against 364 KiB. It avoided all 55 KiB of repeated reads. Both wrote 42 KiB. The last two windows were essentially tied on Penguin.

The comparison concerns these placements and this memory model. Strict Penguin rejected the handwritten DMA-wrap control with a VMEM bank conflict. The unscheduled handwritten pipeline also failed strict scheduling on all five timed windows in both splits. Those failures supply no speedup measurements.

## Dispatch selection

The [ordered experiment](atlas-dispatch-design.md) compares four legal device groupings of a 32 × 32 × 32 MXU0 product with column bias and ReLU. The [grader](../examples/designs/atlas/experiments/compiler/grader/placed.py) replays each image and forwards the actual result across each cut. It uses Merlin's existing comparison search, with three alternating pairs per alternative and three more to confirm an improvement. Both captures selected the fused cover. In the separate weight experiment the two logical products share one launch. Issuing two pushes was slightly faster, so Merlin kept that baseline.

| Operation grouping | Logical regions or tiles | Device launches | Instructions | Penguin cycles | AtlasCore cycles |
| --- | ---: | ---: | ---: | ---: | ---: |
| Product, bias, ReLU separately | 3 | 3 | 91 | 11,201 | 1,591 |
| Product + bias, then ReLU | 2 | 2 | 67 | 8,075 | 1,198 |
| Product, then bias + ReLU | 2 | 2 | 67 | 8,074 | 1,198 |
| **Product + bias + ReLU** | **1** | **1** | **43** | **4,948** | **806** |
| **Two products, separate pushes** | **2** | **1** | **50** | **5,298** | **606** |
| Two products, one retained push | 2 | 1 | 48 | 5,324 | 620 |

The handwritten shared-weight control took 5,090 Penguin cycles for either selection. The fused MXU0 test establishes that the backend obeys Merlin's choice. For the MXU1 workload windows we fixed complete reductions with retained partials in both compilers. The timing advantage on those windows comes from the emitted programs under the same placement. We did not search all legal covers of the whole policy.

We replayed the 13 fresh qualification plans and the 28 larger workload plans with `merlin oot lower --selected-plan`. All 41 produced the same interface the grader used. The driver received no dispatch candidates. After outlining the selected regions, the normal sandboxed compiler reproduced the tile IR, ISA, ABI and machine code for all 45 images.

## Scheduling and promotion

The [scheduling guidance](../examples/designs/atlas/experiments/compiler/scheduling.md) describes hardware limits. The compiler uses those limits after physical allocation. It can fill an issue gap with independent work before encoding a remaining gap of `g` idle slots as `DELAY g-1`. Stalls at a DMA wait can overlap a programmed delay. Elapsed cycles determine the score.

The grader includes scalar instructions in the dynamic issue index, checks LSU drain and register spans, and checks DMA slot ownership through halt even on traces longer than 5,000 commands. An optional [AtlasCore replay](../examples/designs/atlas/experiments/compiler/grader/atlas_core.cc) uses Verilator assertions on the exact FIRRTL used for extraction. The host accepts four requests every seven cycles and replies in order after at least 3–6 cycles. The measured core window starts after program upload and the start write, and runs through halt and DMA drain. The guarded result and ECALL status must match.

We regraded three previous generated compilers on the same fresh qualification split. Each had passed the checks available when it was generated.

| Compiler | Passed checks | Outcome |
| --- | ---: | --- |
| `02f5265` | 12/13 | The DMA-wrap program reused slot 5 without an explicit wait proving completion. It ran correctly under all three tested memory schedules. The admission rule is conservative. |
| `0c2d660` | 11/13 | The DMA-wrap and query × key programs overwrote the high register in a BF16 pair 33 cycles after VSTORE. The RTL requires 35 cycles. Both programs triggered a register hazard assertion on all three schedules. |
| `fa7f306` | 12/13 | The compiler ran out of VMEM bank space on the depth-12,288 reduction. |
| `7240692` | 13/13 | Accepted. All 17 launches completed in both simulators. |

As in [Gemmini](../examples/designs/gemmini/experiments/compiler/grader/README.md), the performance stage compares a candidate with its frozen seed. The held-out Penguin score must improve by at least 2% with no regression in any group. With `--atlas-core` each scored group must also match or improve on RTL. The attention group sums the two image times before comparison. The handwritten reference stays outside the author loop. A self-comparison passed correctness and was denied promotion at exactly 1.000×.

The original grader filled outputs with bitwise-inverted golden bytes. We replaced that fill with a constant BF16 NaN. An independent check of the issued DMA addresses found that both compilers loaded only input slots and wrote only output slots. Recompiling and rerunning the 34 panel images and all 28 generated workload images with the new fill reproduced the binaries, outputs and timings.

We also rebuilt the handwritten reference from the same selected SSA, covering nine directly comparable programs per split and all 28 workload images. All 46 binaries matched the originals and passed AtlasCore on the new frames. Strict Penguin accepted 42 and reported bank conflicts on both DMA-wrap controls and two workload images.

## Larger checks outside the author loop

Seed 47 supplied a new observation. The following checks used the same frozen compiler and the same blocks for both backends. The host restored scales, ran softmax and the remaining graph, and passed live results to the next product. Every device result matched the independent quantized CPU result bit for bit.

| Scope | Physical launches per compiler | K32 products | AtlasCore cycles, generated | AtlasCore cycles, handwritten | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Vision attention head, 1,024 tokens in 128-row blocks | 16 | 4,096 | 404,328 | 730,424 | 1.81× |
| First expert layer, all 15 heads through the MLP residual | 79 | 13,232 | 1,182,394 | 1,983,096 | 1.68× |
| One denoising step using captured keys and values | 1,278 | 212,052 | 18,964,525 | 31,847,153 | 1.68× |

These checks overlap. The first layer alone used nine product sites and retired 134,332 instructions against 312,769. All 79 images also passed in sequence without resetting the core. The larger step included 148 product calls and 596 matrices after splitting heads. We count a physical launch for each program start, independently of how many products it computes.

### One full action chunk

For an additional check we bound the recognized products in Merlin's reference interpreter to the frozen images. Seed 47 supplies synthetic inputs to the pretrained model. The prefix produces live keys and values. Each of ten denoising steps consumes the previous state, then the action decoder returns a 1 × 50 × 32 flow. This validation used a local host driver outside the generation loop. Merlin's regular grader uses the small panel above.

The export has 243 prefix and 148 denoising product sites. Repetition gives 1,723 calls and splitting the attention heads gives 6,915 matrices. Both compilers lowered the same 28 selected SSA programs. We used Merlin's dense block enumeration for the prefix and bounded output windows for the denoiser, keeping each K reduction intact. That produced **20,051 program starts per compiler**, 6,035,814 K32 products and 373,394 BF16 tile readouts.

We replayed every recorded input on both compilers in Verilator, alternating which image ran first. Each invocation started from reset and checked the entire guarded frame. The table sums measured core cycles from start through halt and DMA drain. It excludes reset, upload, submission and host processing.

| Phase | Starts per compiler | Generated cycles | Handwritten cycles | Ratio |
| --- | ---: | ---: | ---: | ---: |
| Prefix with vision and language | 7,271 | 352,511,963 | 597,191,874 | 1.69× |
| Ten denoising steps | 12,780 | 189,645,250 | 318,471,530 | 1.68× |
| **Complete action chunk** | **20,051** | **542,157,213** | **915,663,404** | **1.69×** |

Two repeated windows accounted for 48% of the saved cycles. The 256 × 768 × 128 window ran 2,328 times and saved 107,469,792 cycles. The 50 × 720 × 192 window ran 4,190 times and saved 72,478,620 cycles.

The four scored groups sample five of the 28 source shapes. Those five shapes accounted for 36.7% of the model's matrix multiply-accumulates and 38.8% of generated core cycles. The panel runs just 206 K32 products. Its 1.36× ratio understates the gain on the wider programs. Use the panel for fast feedback and replay the full workload before claiming a model-level result.

| Work over the same launches | Generated | Handwritten |
| --- | ---: | ---: |
| Issued instruction words excluding ECALL | 62,216,121 | 145,063,907 |
| Requested DMA read bytes | 7,659,332,608 | 12,299,927,552 |
| Requested DMA write bytes | 764,710,912 | 764,710,912 |
| Programmed delay cycles | 432,425,656 | 664,545,818 |

The generated schedule pairs independent chains and keeps frequently reused inputs in registers. It issued 57% fewer instructions and requested 38% fewer read bytes. We counted each program's issued instructions and DMA beats, weighted by its actual launch count. Encoded delays and blocked DMA time can overlap. Strict Penguin reported 6,176,073,402 cycles for the generated programs. It rejected two handwritten shapes, 50 × 32 × 720 and 113 × 64 × 113, for VMEM bank conflicts. We omit a full Penguin speedup.

We also ran the 28 programs once each without resetting AtlasCore between programs. All outputs and DMA byte counts matched for both compilers under three memory schedules. The generated programs took fewer cycles in all 84 comparisons. Under heavy backpressure the smallest advantage was just 0.26%. These totals give each program equal frequency.

| DMA request acceptance and minimum reply delay | Generated cycles | Handwritten cycles | Ratio |
| --- | ---: | ---: | ---: |
| Always ready, 1 cycle | 599,082 | 1,006,743 | 1.68× |
| 4 of 7 cycles, 3–6 cycles | 659,924 | 1,115,991 | 1.69× |
| 3 of 17 cycles, 32–84 cycles | 1,915,887 | 2,830,301 | 1.48× |

## Quantization

The [01a workflow](https://github.com/ucb-bar/merlin/blob/c858244731fe6d1ae050a32dd8e9992cd57acbf5/examples/tutorials/01a-nums-to-torchao.ipynb) separates two relevant contracts. MXU0's unit-scale reference rounds each multiply-accumulate. The [SmolVLA reference profile](https://github.com/ucb-bar/atlas-mlir/blob/9aa17af235aeb3bce4bea1f409fb608cc9b1e025/examples/merlin_models/smolvla/README.md) uses dynamic power-of-two scales, E4M3 up to 448, and an MXU1 inner-product tree with a rounded BF16 seed every 32 elements. The host restores the scale once at the end of the reduction. For the panel we calibrate the entire source operand before slicing and padding. The second attention product uses probabilities derived from the restored first result.

The CPU notebook replay passed 28 MXU0 and four MXU1 probes. The Rust inner products matched all 4,096 MXU1 words at depths 1, 32, 33 and 64. Substituting sequential arithmetic on the same bytes changed 0, 724, 679 and 818 words respectively. Some values also exceed the MXU0 domain. On the first expert layer's 2,048 × 720 gate weight, unit-scale encoding zeroed 51.61% of weights. The power-of-two reference zeroed 0.0037%. Relative L2 decoding error fell from 30.58% to 2.67% for that tensor.

The FP32 interpreter agreed with exported PyTorch to 6.87 × 10⁻⁷ relative L2 on the final flow. For the exported graph we quantized each operand independently, per head for batched attention, and kept host operations in FP32. All 352,286,576 unpadded BF16 results and every step matched the quantized CPU reference exactly. Relative to FP32, error grew from 0.78% after one step to **9.59%** after ten, or **9.37%** on the first six action coordinates. In separate CPU checks, quantizing only the prefix gave 4.97% final flow error and quantizing only the denoiser gave 4.80%. These errors exceed Merlin's default FP32 tolerance. This observation measures numerical drift only. It does not establish task success on a robot.

For an independent check we used the [upstream native dispatcher and trajectory](https://github.com/ucb-bar/atlas-mlir/blob/9aa17af235aeb3bce4bea1f409fb608cc9b1e025/examples/merlin_models/smolvla/run_smolvla.py) with the original Atlas-TorchAO `reference_hw` policy and the same synthetic observation. The native policy uses its own BF16 host operations, quantizers and patch convolution layout. A local adapter fed each live operand to the same 28 generated images. Strict Penguin matched the independent integer PyTorch calculation on every BF16 word, all ten steps, the padded flow and the 50 × 6 normalized actions. The native dispatcher also checked one full reduction per call. All 303 active weight tensors matched the pinned checkpoint after encoding.

| Normalized actions on seed 47 | Relative L2 against FP32 PyTorch |
| --- | ---: |
| Unquantized native BF16 policy | 0.34% |
| Exported graph with quantized products and FP32 host | 9.37% |
| Native `reference_hw` policy, CPU and generated backend | 14.92% |

The two quantized runs have different host semantics and their own goldens. With identical output initialization, 20,049 of the 20,051 input frames differed between the two runs. Strict Penguin completed the native policy. The additional AtlasCore replay of native inputs stopped at a checkpoint with 2,590 matched pairs, all exact. Three more generated launches passed and await their handwritten counterparts. The complete AtlasCore comparison above uses the exported graph only.

No dataset inverse normalization or evaluation episodes were used. The [application spec](../examples/designs/atlas/spec/app.py) leaves the quality threshold and evaluation split open.

## Reproduction

The historical run used model2MLIR `f19f492`, CPU Torch 2.10, xDSL 0.72, SmolVLA `5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6`, 512-pixel images and 48 language tokens. Seeds 0 and 23 supplied development and qualification. Seed 47 was reserved for additional validation. The encoding and arithmetic source hashes are pinned to Atlas-TorchAO `6400f1258d`.

The staged run used the installed Codex CLI 0.174.0 in the local kit, with a two-round functional limit. The checked-in CLI pin was unchanged. Device measurements used strict Penguin `2bfb6b41` with RTL numerics and Atlas NPU `0079c054` with firtool 1.75 and Verilator `566f4e6e`. Penguin and AtlasCore model memory timing differently. Neither time includes host operations, submission, program upload or a complete SoC.

A clean kit prepared with the pinned CLI 0.177.3 passed both sandbox probes and reproduced the RTL facts, core executable, public inputs and starter. A clone of the accepted compiler reproduced the full held-out verdict. Rebuilding the panel changed the private operands in 12 of 17 launch frames. All 17 programs, layouts and device timings stayed identical and all 13 checks passed.

The generated xDSL dialect verified all 62 tile modules. The native MLIR ISA encoder reproduced their 97,806 instruction words including ECALL. The native tile tool accepts the 50 matrix-only modules. The other 12 use bias or ReLU operations that the generated conversions define in xDSL. Separately, the pinned Lean replay checked 17 MXU0 quantizer edge cases.

The original host reported memory exhaustion, a kernel memory warning and a filesystem checksum error. We excluded interrupted runs and two inconsistent inputs, rebuilt the native reference from the checkpoint and repeated the generated programs with independent output initialization. One input byte in a saved frame differed from the captured operand. Both compilers passed when we reconstructed the frame from the capture. The cause remains unknown. Repeat on a healthy machine before hardware signoff.

The seeded reference, tile evaluation, FP32 batch recognition, loop interpretation, typed image handling and greedy cover adapt the corresponding [Merlin migration sources](https://github.com/ucb-bar/merlin/tree/c858244731fe6d1ae050a32dd8e9992cd57acbf5/src/merlin). Atlas-specific arithmetic selection, layout, timing and trace checks live in the experiment.
