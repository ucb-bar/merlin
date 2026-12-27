# Atlas compiler experiments

Start with the [synthetic performance checks](#synthetic-performance-checks) for a staged run on MXU0, MXU1 and the vector unit. Use the smaller [placement experiment](#generate-a-compiler-for-selected-atlas-dispatches) to compare MXU0 fusion and reuse. Both take selected operations in `merlin_iface`. The optional [shape sweep and workload windows](#shape-sweep-and-workload-windows) run after compiler selection. See the [cross-target coverage table](../../../../../docs/atlas-test-coverage.md) for checked cases and timing boundaries.

## One Atlas MXU0 product

This experiment asks a compiler agent to lower one captured 32×32 FP8 matmul to a device image. Both xDSL conversions start empty. The single-round `run.json` grades correctness in Penguin. Preparation also emits an optional `staged.json` for optimization on the Atlas SoC RTL. The arithmetic, DRAM layout and compiler interface are in the [compiler task](task.md).

## Prepare without running an agent

From the Merlin root, use the [AtlasCore extraction](../../README.md#rtl-facts) for the revision in `spec/config.py`. Set `MERLIN_EXT_PENGUIN` and `MERLIN_PENGUIN_MODEL` to the pinned [Penguin checkout and release binary](../../sims/README.md). Use a fresh directory.

```sh
src=examples/designs/atlas/experiments/compiler
kit="$TMPDIR/atlas-mxu0"
merlin oot sims --target atlas --check
python "$src/prepare.py" --facts out/tools/circt/atlas --out "$kit"
python -m pytest -q "$kit/starter/tests"
```

Preparation exports the design, checks it against RTL facts and generates a starter for inspection. The compiler loop creates its own workspace from the same configuration. The ordered FP8 support probe publishes the capture, physical candidates, virtual dispatch search, pinned virtual plan and public operands in `public/`. Both the agent and the OOT driver can read these files alongside the public source. The independent golden stays with the evaluator.

## Optional shared scheduler

Add `--shared-schedule` to any Atlas `prepare.py` command. Fresh functional and staged runs then start from the supplied xDSL template. The default leaves scheduling entirely to the compiler author. Both conditions get the same [hardware guidance](scheduling.md), placements and grading rules.

After physical allocation the backend describes register and memory accesses, ports, latencies and issue costs. It can use `schedule_fixed_block` to overlap independent instructions in source order or propose a different order with `make_timing_plan`. Merlin checks the proposal against the original instructions. `materialize_timing_plan` emits the selected order and fills idle slots using the backend's delay encoder. Fixed blocks must end at a drain. Asynchronous DMA needs actual completion events. The optional `apply_completion_plan` helper waits immediately after each launch. A backend that overlaps transfers must track them through their real waits.

The following check uses Python 3.12 and the project's xDSL pin. It loads the isolated starter, schedules a load and store with independent arithmetic, then checks the encoded delay words. It needs no agent or simulator.

```sh
python -m pytest -q examples/designs/atlas/experiments/compiler/test_prepare.py -k shared_schedule
```

For a paired comparison, freeze the inputs, placements, starting compiler, timing guidance and budget. A run seeded from an existing compiler uses that repository in place of `starter/`. Include the scheduling files in the treatment seed before starting a seeded comparison. Check their hashes against `scheduling.json` and trace the materialized calls through to the submitted ISA. A file import alone cannot establish use. Record time through the first verified 10% gain separately from the existing 2% promotion gate. Keep final device cycles and host-inclusive latency separate.

## Check privately

Keep saved images, simulator checkouts, reference repositories and prior runs outside the experiment. Set `MERLIN_AGENT_DENY` to their colon-separated absolute paths. The kit's private `.env` records the pinned Penguin locations for the public-check broker. For the optional regression controls, set `MERLIN_RTL_FACTS` to the extracted facts directory and point the fixture variable at a private single-product compilation with `program.bin` and either its `compile.json` and ISA stage or the earlier `stages/isa.mlir`.

```sh
MERLIN_ATLAS_MXU0_FIXTURE=/private/control python -m pytest -q "$src/grader/test_grade.py"
python -m merlin.agent doctor "$kit/run.json"
```

Require both sandbox checks to pass before launching. A missing sandbox is a setup error (exit 2). During the round the agent can call `oot_check_public` for a Penguin verdict on the public operands. The submission grader compiles once, independently re-encodes the ISA and chooses fresh operands after compilation. Each execution must use MXU0, write all 1,024 BF16 words exactly and preserve the inputs, slot padding and both guard lines. The golden comes from Merlin's independent numerical reference. Both checks follow the issued instructions to verify channel and command-slot ownership through halt.

## Launch separately

```sh
python -m merlin.agent run "$kit/run.json" --run-dir "$TMPDIR/runs/first"
```

## Generate a compiler for selected Atlas dispatches

Use the frontend environment with Torch, model2MLIR (including `m2m.contract_tile`), Merlin, and the Atlas facts above. The placed experiment uses strict Penguin at `2bfb6b41e91940bfbea4ce596a665b2ccf669636`, built in release mode with `rtl-numerics`. Set the same two Penguin environment variables and keep the handwritten compiler and old runs in `MERLIN_AGENT_DENY`. Check the Codex version in the prepared `run.json` against the available CLI before running.

```sh
src=examples/designs/atlas/experiments/compiler
kit="$TMPDIR/atlas-placed"
run="$TMPDIR/atlas-generation"
python "$src/prepare.py" --out "$kit" --facts out/tools/circt/atlas --shared-rhs --ordered
python -m merlin.agent doctor "$kit/run.json"
python -m merlin.agent run "$kit/run.json" --run-dir "$run"
```

- `--shared-rhs` exports two independent FP8 products with the same weight argument and two BF16 outputs. Optionally pass two existing bound bundles after the flag, development first. Merlin compiles the separate and retained selections for the same data. The grader checks the latest weight push consumed by each product, including repeated writes to a slot. Both selections run two logical tiles in one launch.
- `--ordered` adds one 32×32×32 product with column bias and ReLU. The existing support generator captures the source and CPU golden. Merlin outlines each of the four all-device covers. The grader compiles one image per selected region and checks the actual BF16 value passed to the next image. The host transposes the input weight, links the calls and widens the result to FP32.
- The OOT input is `merlin_iface`. The generated compiler owns both conversions and the static schedule. The final stage is the branch's `encoded_isa`. The evaluator validates the input and image hashes, re-encodes ISA, checks DMA retirement and compares guarded memory. Qualification uses different operand data. Keep it private.

After a successful run, use its accepted tag to compare covers without another author round. The following example uses `version-1`.

```sh
git clone -q --branch version-1 "$run/oot.git" "$TMPDIR/atlas-qualified"
export MERLIN_LOOP_WORKSPACE="$TMPDIR/atlas-qualified"
export MERLIN_LOOP_DENY="$kit/grader:$kit/sims:$run${MERLIN_AGENT_DENY:+:$MERLIN_AGENT_DENY}"
python "$kit/grader/placed.py" --compare --out "$TMPDIR/atlas-public"
python "$kit/grader/placed.py" --qualification --compare --out "$TMPDIR/atlas-held"
python "$kit/grader/placed.py" --qualification --compare --exhaustive --out "$TMPDIR/atlas-control"
cmp "$TMPDIR/atlas-held/selected-plan.json" "$TMPDIR/atlas-control/selected-plan.json"

# Fix the number of launches at one for every cut of each ordered chain.
python "$kit/grader/placed.py" --qualification --compare --single-image --out "$TMPDIR/atlas-one-image"

# Replay the two independently selected plans against their matching bundles.
merlin oot lower "$MERLIN_LOOP_WORKSPACE" --design "$kit/spec" \
  --bundle "$kit/grader/qualification/ordered" --selected-plan "$TMPDIR/atlas-held/selected-plan.json" \
  --out "$TMPDIR/atlas-ordered-replay"
merlin oot lower "$MERLIN_LOOP_WORKSPACE" --design "$kit/spec" \
  --bundle "$kit/grader/qualification/bundle" --selected-plan "$TMPDIR/atlas-held/weights/selected-plan.json" \
  --out "$TMPDIR/atlas-weight-replay"
```

Merlin qualifies every cover, then uses `compare_choices` to time the frozen images. Each comparison alternates three pairs against the split baseline. The winner must improve again in three fresh pairs. With matching deterministic Penguin receipts, a strictly slower cover can skip repeat timing. Ties stay in the queue. Use `--exhaustive` to repeat all comparisons. The [ordered fusion experiment](../../../../../docs/dispatch-egraph-plan.md) describes the guards and fallback.

By default, every ordered dispatch has its own launch and checked readback. Use `--compare --single-image` to pass consecutive dispatches to the frozen compiler together. This requires a single-use chain on one mapping. Each dispatch and BF16 commit remains explicit in the interface. The grader checks the combined image and final readback, and times every cut without adding isolated region costs. Compare `logical_regions`, `launches` and each binary's `image_sha256` in the receipts. A compiler can lower several legal cuts to identical instructions.

On a performance kit, `--compare` also tests launch boundaries for neighboring products that share a live operand. See `shared_lhs/launch-search.json` and `shared_rhs_tail/launch-search.json` in the output directory. Each trial keeps the full reduction and checks every output against the original golden. The selected groups identify the original ports and compiled images. These are device timings. The comparison leaves the fixed compiler score unchanged.

Use `--compare --soc` for a separate comparison of those launch boundaries on Shuttle and Atlas. The compiler still has to pass the functional panel. The search runs the complete split and grouped plans in separate SoC resets and repeats a winning pair for confirmation. Each reset stages a single guarded frame. Only a stored input with an exclusive address may persist across calls. Within a call, the next image can reuse an unchanged argument at the same address. All results are copied back and checked in source order.

```sh
python "$kit/grader/placed.py" --public --compare --soc --out "$TMPDIR/atlas-launches"
```

Read the paired warm cycle counts and setup costs in each `launch-search.json`. They include the host work for the packed inputs and every image upload, wait and readback. The `selected` field counts outputs per image. For example, `2` means one launch for two outputs and `1+1` means two launches. Read the physical counts in `metrics.selected_launches`. The panel's original timing remains a device measurement. Use `--unpinned` only for diagnostic comparisons. This mode leaves ordered cover selection and the promotion score unchanged.

Inspect `dispatch-egraph.mlir` for the equivalent producers and `dispatch-search.json` for their costs, skipped trials and confirmed plan. The performance kit places the other ordered results under `ordered_scale/` and `ordered_subtract/`. See `metrics.selected_covers` in the verdict. Retention samples live in `weights/shared_rhs/dispatch-search.json` and `partials/partial/dispatch-search.json`. Each `verification.json` reports physical launches and device cycles. The OOT sees the selected SSA operations. Only the four all-device covers have comparable Penguin timings. Optional AtlasCore replay checks the same images separately. Both exclude host work.

## Synthetic performance checks

Use the RTL facts, the Atlas design and the frontend above with model2MLIR `f19f492`. Preparation gets its MXU1 quantizer from `starter/frontend/torchao_quantizer.py`. A separate NumPy reference checks the encoded operands and every rounded BF16 partial. Synthetic preparation needs neither a checkpoint nor a reference compiler.

The default `tensor` recipe preserves the original calibrated tests. Pass `--recipe tile_static` for calibrated activations and grouped weights or `--recipe tile_dynamic` for live activation scales. The recipe enters the split cache key and each performance study. It applies to the MXU1 products. Calibration stays outside timing. The scaled grid and eligible attention products restore their shared BF16 scale on the VPU after the last K panel. For optional weight optimization, use the [model quantizer](../../../../../docs/fusion-dispatch-quantization.md#calibrate-an-exported-model) on a connected graph with its stored parameters.

```sh
src=examples/designs/atlas/experiments/compiler
kit="$TMPDIR/atlas-performance"
run="$TMPDIR/runs/atlas-performance"
python "$src/prepare.py" --out "$kit" --facts out/tools/circt/atlas \
  --performance --atlas-core path/to/AtlasCore.fir
python -m merlin.agent doctor "$kit/staged.json"
python -m pytest -q "$kit/starter/tests"
```

For AtlasCore, supply the exact FIRRTL from fact extraction and make firtool and Verilator available. Preparation checks the FIRRTL hash, builds the core with assertions enabled and pins the executable. Omit `--atlas-core` for a Penguin-only check. Include it when qualifying a compiler for hardware. A legal Penguin row schedule can still trigger a whole-register hazard on AtlasCore. Add [`--shared-schedule`](#optional-shared-scheduler) to include the scheduler. For matched runs, supply the same private `MERLIN_EVAL_SEED` to both preparation commands. Use separate kit and run directories. Keep earlier experiments, other kits, the reference compiler and private data in `MERLIN_AGENT_DENY`.

Each generated test starts with a PyTorch module. For logical matrix products, preparation exports and replays `source.pt2`, applies the generated quantizer, checks every replacement, and compares the saved quantized program against model2MLIR. The physical inputs are the observed tile operands. A separate reference checks the BF16 results. Standalone BF16 operations take typed PyTorch inputs directly. Existing pre-bound bundles explicitly supplied to `--shared-rhs` keep their original provenance.

The shared Merlin cache stores each checked split through the selected `merlin_iface` input. It keys on the design, hardware facts, generator and frontend sources, numerical dependencies, execution settings and the split's seed or capture hashes. Use the same private `MERLIN_EVAL_SEED` and `MERLIN_CACHE` with a fresh `--out` to reuse every split. The development seed is fixed. Check `grader/*-cache.json` for the keys and `grader/held-out.json` for the sealed panels. Keep both and the cache private. Each run binds its own grader and simulator evidence, compiles the selected interface again and reruns the simulations.

Development and qualification use the same 19 base cases with different inputs. Each of the five scored Penguin kernels contributes one speedup ratio. The shapes below are logical M×K×N for the current 32×32 design.

| Kernel | Cases | Purpose | Scored choice |
| --- | ---: | --- | --- |
| MXU0 pair sharing one weight | 2 | Compare separate pushes with one retained push | Retained |
| MXU0 product, bias and ReLU | 4 | Check all four legal device partitions, including the intermediate BF16 results | Fully fused |
| MXU0 product with column subtraction or scale | 4 | Compare split and fused execution for each, checking the distinct BF16 rounding rules | No |
| MXU1 32×33×32 | 2 | Keep the rounded partial or read it out and reload the BF16 pair | No |
| MXU1 32×1056×32 | 1 | Carry a rounded partial through 33 steps, one input pair beyond the register file | Yes |
| MXU1 32×256×64 | 1 | Reuse activations across output columns | Yes |
| MXU1 63×225×31 | 1 | Reuse weights across rows with tails in all three dimensions | Yes |
| MXU1 128×64×288 with a column scale | 1 | Reuse DMA slots and check physical register bank conflicts across 36 VPU exits | No |
| MXU1 64×64×192 with a column scale | 1 | Check overlapping MXU and VPU writes with one output column group per VMEM bank | SoC only |
| MXU1 64×64×512 with a column scale | 1 | Fill every physical register bank pair if one row of results is kept live | No |
| MXU1 32×8224×32 | 1 | Require staging space reuse past one VMEM bank | No |

The [shape rules](performance.py) use the tile, register file, accumulators, weight slots, DMA channels and bank size. The shared planner checks storage and rejects duplicate padded grids. The host pads the tiles. A numerical boundary inside the long products makes a missed BF16 rounding step observable after cancellation. Preparation compares raw BF16 values against independent integer arithmetic and verifies each selected plan reproduces its interface.

Use `--performance --recipe tile_vpu` to add one scored attention case. It uses the `tile_static` scales and replaces the connected row softmax in the quantized PyTorch graph. Development and qualification use two heads, one per accumulator, with 32 queries and 63 keys. The heads share K, V, a live mask and the PV scale. Each has its own Q and score scale. The held-out case uses one head with 33 queries and 97 keys. All use width 64. The compiler must compute the scores, masked probabilities and final products in one image. Only the final products can return to host memory.

Use `--long-attention` with that recipe to require one additional correctness case on development and qualification. The PyTorch source uses boolean scaled dot product attention (SDPA). A single query tile attends to one key panel per BF16 register pair, giving 32 queries and 1,024 keys on this design. Keeping every score live would fill the register file. The case includes an empty row and checks the complete reduction in one image. It has no timing vote. Use a fresh kit and the same options for both compilers.

The numerical recipe uses BF16, 32-lane row reductions, Q12 exponential interpolation and an FP8 probability scale of 2⁻⁸. The capsule requires a power-of-two attention scale and unmasked logits in [−32, 32]. An independent reference checks packed operands, rounded products and output bits. The separate comparison with FP32 in `timing.json` describes quantization error and does not change the grading tolerance.

The generated quantizer can isolate an eligible attention region in a larger graph. It keeps the surrounding operations, packs live inputs for each head and restores the original result shape. Only the exported device call carries `prov.softmax`. The score product, masked scores and probabilities must be private to the region. An extra reader or unsupported scale leaves the quantized computation intact. Packing requires at least one visible key per row unless model2MLIR's boolean SDPA guard explicitly returns zero on empty rows.

For an attention block with stored projections, use the same generated quantizer for the linear and attention calls. The linear boundary reuses the calibrated scales, or recomputes a dynamic activation scale for each row panel. Bias and output views stay in the surrounding graph. The example uses a saved PyTorch export `source` and its `inputs`. Use separate calibration samples for an accuracy study.

```python
from m2m.quantize.authored import rewrite
from merlin.compiler.quantization.capture import export_tiles

rule = quantizer("mxu1_matmul", calibration_samples=[inputs], recipe="tile_vpu")
graph, _ = rewrite(source, rule)
devices = rule.outline_linears(graph) + rule.outline_attention(graph)
calls = []
handles = [device.register_forward_pre_hook(lambda op, args: calls.append((op, args))) for device in devices]
result = graph(*inputs)
for handle in handles:
    handle.remove()
program, converted = export_tiles(*calls[0])
```

To compare single heads and grouped queries, repeat the rewrite with `rule.outline_attention(graph, group=True)`. A group needs explicit repetition of both keys and values through expansion and reshape, and a mask broadcast over heads. Queries retain independent exponents. Verify each image on the target and keep the single-head version if the group does not fit. Equal example values alone never justify sharing.

To check automatic placement, lower the development head with a frozen compiler, then replay the resulting choices. The OOT manifest must declare both `dispatch_tile` and `dispatch_ordered` for the numerical mapping.

```sh
head="$kit/grader/development/performance/attention"
merlin oot lower "$MERLIN_LOOP_WORKSPACE" --design "$kit/spec" --bundle "$head/bundle" --out "$TMPDIR/atlas-head"
cmp "$head/placed/attention/interface.mlir" "$TMPDIR/atlas-head/attention/interface.mlir"
merlin oot lower "$MERLIN_LOOP_WORKSPACE" --design "$kit/spec" --bundle "$head/bundle" \
  --selected-plan "$TMPDIR/atlas-head/selected-plan.json" --out "$TMPDIR/atlas-replay"
cmp "$TMPDIR/atlas-replay/attention/interface.mlir" "$TMPDIR/atlas-head/attention/interface.mlir"
```

Launch separately after the checks pass.

```sh
python -m merlin.agent run "$kit/staged.json" --stage functional --run-dir "$run"
python -m merlin.agent run "$kit/staged.json" --stage performance --run-dir "$run" --resume
```

1. Development supplies the public MLIR. Qualification checks the same placements with independent operands. Both check the complete guarded frame and the issued commands.
2. The performance stage compares against the frozen functional compiler on fixed placements. Promotion requires at least 1.02× geometric mean speedup on strict Penguin at confirmation, with no scored group regressing. With AtlasCore enabled each scored group must also match or beat the baseline there. The separate `--compare` experiment above measures which placement wins.
3. After selection, the runner checks two new padded grids, a dependent matrix/vector chain and four standalone BF16 operations. The four operations cover signed zeros, subnormals, cancellation and rounding. They stay outside the speed score. The chain invokes the same fused region twice with shared weights. The second invocation consumes the requantized first readback. These results cannot affect selection or promotion. Inspect `stages.json` and `final/<commit>.json` for the frozen result. Report Penguin predictions and AtlasCore device cycles separately. Neither includes host work or full SoC memory timing.

## Host and device timing for placed programs

Add `--soc` to `prepare.py --performance` with the pinned EE290 simulator and RISC-V toolchain. This selects paired Shuttle and Atlas RTL speedups for fused bias and ReLU, the shared activation across columns, the scaled MXU1 grid and, with `tile_vpu`, the attention head. Both the Penguin and SoC confirmation tiers require at least 1.02× geometric mean speedup with no scored regression.

With `MERLIN_LOOP_WORKSPACE` set to the compiler and `MERLIN_BASELINE` to the frozen reference, run `python "$kit/grader/placed.py" --speed --soc --out "$TMPDIR/atlas-pair"`. The driver initializes one guarded DRAM frame and keeps stored weights and static calibration factors there. It checks two calls on the same operands and reports setup and the first call separately. The second call includes refreshing live inputs, uploading instructions, launching and polling, and copying outputs. The poll already covers Atlas DMA and computation. The profile reports issued DMA loads, stores and waits separately from bytes transferred.

Read `metrics.profile_by_program` in the grading result. The `work` counters distinguish selected tile and ordered dispatch operations from physical image launches. `useful_macs` counts unpadded products. `issued_macs` counts executed first and continuation products at the hardware tile size. The `bytes` counters distinguish live inputs staged by the CPU from resident operands and device DMA traffic. The warm total is `stage + upload + launch_wait + readback`. If an RTL monitor supplies `active_cycles`, that interval falls inside `launch_wait` and includes device stalls. Without a trace, activity is unknown.

On a kit with workload captures, `--workload --soc` checks individual packed calls. It includes device normalization for connected attention and excludes host operations between images. Use a linked host driver for end-to-end timing.

Each recipe has its own exact golden. With 30 equal valid scores and two masked scores, the [VPU reciprocal check](grader/test_grade.py) gives FP8 byte `0x50` for each valid probability under `tile_vpu`. The FP32 softmax in `tile_static` gives `0x51` at the same scale. Compare compiler speedups within one recipe and report any change of arithmetic separately.

## Shape sweep and workload windows

Add `--sweep` to `--performance` to check a frozen compiler on a separate MXU1 sweep. For 32-wide tiles each axis uses 1, 2, 4, 8, 16, 31, 32, 33, 63, 64 and 65. The joint narrow cases and 33×34×35 tail bring the total to 40 distinct logical shapes. Each of the eight padded grids gets one timing vote. All 40 results must match.

Add `--workload` once per FP32 capture. Keep the source exports so preparation can replay the parent PyTorch programs on their original inputs. The CLI reads the captured ATen CPU profile and uses model2MLIR's single-threaded deterministic settings. Run captures with different CPU profiles in separate processes.

Preparation checks parameters, buffers, constants and phase outputs bit for bit. It samples operands at the saved ATen sites and records their names in `study.json`. Older exports can use unambiguous module paths. The independent MLIR replay checks the selected operands and phase outputs with the FP32 policy. A small FP32 difference can change a quantized byte, so calibration and the independent encoder both use the PyTorch values. The actual FP8 window must have a nonzero reduction lane in common, including on head zero of a batched product. A chain uses the restored first result and the captured host operations to compute its second activation.

With the checkpoints already available locally, run the following commands.

```sh
python -m m2m.cli capture "$M2/workloads/tiny_llama" --format fp32 --keep-exports --out "$TMPDIR/tiny"
python -m m2m.cli capture "$M2/workloads/resnet50_v1_5" --format fp32 --conv-lowering im2col \
  --keep-exports --out "$TMPDIR/resnet"
python "$src/prepare.py" --out "$TMPDIR/atlas-transfer" --facts out/tools/circt/atlas \
  --performance --sweep --workload "$TMPDIR/tiny" --workload "$TMPDIR/resnet"
```

Set `M2` to the model2MLIR checkout. Selection uses the captured dataflow and tile geometry. Static scales use the full parent operand or output-channel panel. Dynamic scales use complete row groups, whole im2col activations or whole attention heads. Every selected window keeps all K panels. With multiple captures, the studies live under `grader/workload/performance/w0/`, `w1/` and so on in argument order. The sweep and workloads are final checks only.

When a dense product has no sibling sharing its input, the sampler can include a neighboring output column tile in the same call. It keeps the tail and reserves space for the BF16 scales. Compare `sampled_product_macs` with `source_product_macs` in `study.json` to see how much of the captured matrix work the samples represent. The source count includes repeated sites and phase repetitions. Neither number measures time spent on the device.

For each workload window, preparation reads the multiplier from the quantized PyTorch graph and checks it against the independently computed exponents. A normal BF16 scale at most one can run on the VPU after the final MXU readout. Each distinct scale group needs one broadcast tile. If the factors exceed the numerical or storage limits, the image returns raw BF16 and the host restores the scale. See `restored` and `scale_bytes` in `timing.json`. Host operations between images remain outside the packed-call timings.

## SmolVLA evaluation

For SmolVLA, use a reserved observation.

```sh
revision=5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6
bundle="$TMPDIR/smolvla-evaluation"
python -m m2m.cli capture smolvla --format fp32 --seed 47 --keep-exports \
  --set checkpoint.revision="$revision" --out "$bundle"
python "$src/prepare.py" --out "$TMPDIR/atlas-evaluation" --facts out/tools/circt/atlas \
  --performance --atlas-core path/to/AtlasCore.fir --workload "$bundle"
```

Use this kit's `staged.json` for both stages. The workload adds a final tier alongside the held-out synthetic checks. It changes no public program, performance weight or promotion check. The pinned capture yields five device programs in four groups by default. The two sides of attention share one group, with the mask, scaling and FP32 softmax replayed during preparation. With `--recipe tile_vpu` the selected head runs in one image, giving four programs in four groups. These windows cover selected products. End-to-end policy accuracy and latency require separate measurements.

`grader/workload/performance/study.json` records sites, shapes and selection. `timing.json` records the windows, FP32 replay and reference versions. The [earlier SmolVLA experiment](../../../../../docs/atlas-smolvla-performance.md) used application windows during optimization. Keep its results separate.

### Replay a complete captured phase

After selection, use a frozen compiler and a kit prepared with `--performance --recipe tile_vpu --workload "$bundle"`. Include `--atlas-core` at preparation to require a second simulation on every call. The replay runs independently of the author and promotion gates.

```sh
export MERLIN_LOOP_WORKSPACE=/path/to/frozen/compiler
python "$kit/grader/phase.py" --bundle "$bundle" --program flow_denoise \
  --group-heads --group-projections --out "$TMPDIR/flow-grouped"
python "$kit/grader/phase.py" --bundle "$bundle" --program flow_denoise \
  --out "$TMPDIR/flow-split"
```

The evaluator checks the prepared PyTorch export, calibrates on its saved inputs and runs the original quantized graph as the reference. It outlines calibrated projections and eligible attention. The rest of the graph stays in PyTorch. Programs with the same tile graph can reuse their compiled image within this run. Every invocation still gets a fresh guarded frame, numerical check and simulation. The next operation receives the device readback.

- `--group-heads` shares explicitly repeated keys and values with a common mask. Each query keeps its own scale.
- `--group-projections` shares the same activation across adjacent bias-free projections. The weights must occupy complete output panels and keep their individual calibration. The padded operands, output and scale columns must fit the study's storage budget. Compilation still checks the whole image. Omit either option to measure its split control.
- `--window-projections` cuts a large projection into consecutive groups of complete output tiles that fit that same budget. Each launch preserves all K panels and the original scale. Use this for a projection that exceeds image limits. Streaming compilers can handle some larger grids in one call, so keep the unsplit measurement when possible.

Read `sites.json` for quantizer decisions, `image-*/placed/` for selected interfaces, `call-*/verification.json` for actual launches and `summary.json` for totals. `coverage` counts original products and useful MACs once per source site. `device_only` counts executed launches, logical dispatches and issued MACs including padding. Final outputs must match the quantized computation bit for bit. FP32 errors are separate diagnostics on the evaluated inputs. The host is untimed. This check covers one invocation of one phase. A compilation refusal or a failed check stops the run.

For an independent observation, capture the same checkpoint with a second seed and prepare both bundles with `--workload "$bundle" --workload "$evaluation"`. Use the first capture for calibration only.

```sh
python "$kit/grader/phase.py" --bundle "$evaluation" --calibration "$bundle" \
  --program flow_denoise --group-heads --group-projections --out "$TMPDIR/flow-transfer"
```

Both captures must have identical MLIR, signatures and weights. The evaluator checks that the live input bytes differ. Compare `sites.json` with the calibration run to verify that the fixed exponents have not changed.

## Staged RTL optimization for the single product

The functional stage retains the format and Penguin gates. Its winning image must also pass on the pinned `verilator-atlas` with private inputs before the performance stage can begin. Merlin uses this compiler as the fixed baseline for stage selection and confirmation. The three arms explore data movement and tiling, scheduling and synchronization, and fusion and residency. Each keeps both correctness gates. Merlin can integrate changes across arms, repair a failed confirmation and fall back to the functional compiler.

The public objective is baseline cycles divided by candidate cycles for the same captured program and operands. Both images go through trusted re-encoding, fresh Penguin checks and the same RTL host harness. Confirmation reruns both images on public inputs and on a separate private operand pair fixed when the kit was prepared. Both pairs must reach 1.02× on the unrounded cycle counts. The engine build, source, image, operands and guarded golden have content hashes in the verdict.

| Feedback | Interpretation |
| --- | --- |
| Penguin cycles, retired instructions and per-unit utilization | Functional-model diagnostics. The utilization values describe Penguin's MXU, vector and DMA models. |
| Requested DMA bytes per direction, wait and vector load/store counts, encoded delay cycles | Merlin CCA follows the image's resolved control flow. A wait count describes synchronization instructions. Actual stall duration, DMA overlap and bytes attributable to spilled intermediates require additional RTL signals. |
| Host `rdcycle` on EE290SimConfig with `mm_magic` | The scored window includes launch, synchronization and polling until normal halt. Input initialization, IMEM load/readback and guarded output comparison are outside it. The host owns the timer. |

Timing admission currently requires resolved, whole-beat DMA within the ABI aperture and evidence that every active channel was waited on before halt. An image with unresolved control flow or outstanding DMA cannot establish this measurement boundary. The host checks the complete DRAM frame after the timer stops.

Use the RISC-V toolchain and riscv-tests from `MERLIN_EXT_CHIPYARD` together with the pinned simulator from `MERLIN_EXT_ATLAS_CHIPYARD` or `MERLIN_ATLAS_VERILATOR`. Check the engine pin and both sandbox probes before starting stages. Keep the same prepared kit and run directory when resuming. [Atlas simulator setup](../../sims/README.md)

```sh
merlin oot sims --target atlas --check
python -m merlin.agent doctor "$kit/staged.json"
python -m merlin.agent run "$kit/staged.json" --stage functional --run-dir "$TMPDIR/runs/atlas-staged"
python -m merlin.agent run "$kit/staged.json" --stage performance --run-dir "$TMPDIR/runs/atlas-staged" --resume
```

## Workloads for subsequent stages

Use the standard capsule index and its sibling `candidates.json` or `dispatch-search.json` files to inspect the existing opportunities. From a generated Atlas OOT, this lists the MXU0 source captures and shared-weight tile fixture.

```sh
jq -r '.programs[] | select(.origin.mapping == "mxu0_matmul") |
  [.directory, (.origin.form // .origin.kind), (.origin.geometry // ""), .program_sha256] |
  @tsv' tests/capsules/index.json
```

| Existing workload | Opportunity | Evidence required for scoring |
| --- | --- | --- |
| Declared 64×128 by 128×64 product and combined M/N/K tail | Alternative blocking, DMA overlap, weight reuse and accumulator continuation | A baseline image that assembles every logical output and preserves guards and tail padding |
| Two tiled products sharing one weight argument | Compare separate products with a packed product and retain weights | Physical operands and checked assembly of the selected rows. The distinct-weight rejection is a discovery regression. The inventory has no separate paired distinct-weight execution capsule. |
| Ordered matmul with bias and ReLU, one tile or two K panels | Retain BF16 intermediates and delay the epilogue until reduction completes | A checked physical bias layout and baseline writeback for the full result |

Admit each larger workload after its baseline passes both functional and RTL output checks on the same contract. Keep optimization inputs public and reserve separate inputs for confirmation.

For a full SoC comparison with atlas-mlir, compile the identical ordered recurrence with `atlas-opt` and `atlas-emit`. Check the emitted binary and layout manifest against the same A, transposed W, two-plane BF16 output and guard addresses, then pass its image through the same numerical checks and RTL harness. Record both compiler revisions and use the same kit, SoC binary, memory model, initialization and timing window.

For the 21-capsule backend, the [dispatch experiments](../dispatches/README.md) include the published OOT, measured fusion and weight reuse, and the TinyLlama layer replay.
