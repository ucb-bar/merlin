# Compiler optimization and qualification

```text
   declared computation / PyTorch export      target spec + RTL facts
          |                                           |
          v                                           v
   normalize -> global rewrite -> place standard MLIR calls
                                      |
                                      v
                   program schedule: host and device SSA edges
                          |                         |
                  host lowering                target schedules
                          |                         |
                          +-- native link and run --+
                                      |
                     independent outputs + events + cycles

   expert sources -> pinned binaries -> CCA -> observed effects
                                                   |
                      compiler rule and legality <-+
```

## Review the compiler

1. Open the placed `interface.mlir` and `program-schedule.mlir` together. Find each outlined `func.call`, the originating SSA inputs, every result port, and its consumers. `merlin schedule program PLACED --schedule SCHEDULE --out DIR` rebuilds the graph from the original payload and verifies the recorded schedule. Reordering opaque host effects or substituting a same-shaped output is rejected by the checked host ABI.
2. Inspect `lowering.json` for the pass order, options, implementation digests and before/after IR digests. For device schedules, inspect the family's checked realization and its limits. Optional residency is selected from current graph candidates by capability. The backend qualifies the physical realization and otherwise uses the host-materialized route.
3. Follow a CCA finding to its load and consumer events and its memory/configuration evidence. Compare like computations and preserve numerical and completion obligations when turning a finding into a compiler policy. Confirm the change on the candidate's linked binary and independently generated outputs.
4. Inspect `program-schedule-lowering.json` where the backend uses Merlin's canonical call ABI. Merlin reconstructs the host graph from the original payload, checks each ordered call, and binds the verified graph to the device code identity. Backends that rewrite host arithmetic must establish the rewritten payload before issuing this proof. Native sessions link each phase's proof and object through `assembly.json`. Annotated Spike measures the linked session as one counter window and reports aggregate commands.

## Schedule a device region and check what ran

```text
placed Linalg/SCF whole program
  +-- host/device graph and ordered SSA results -> host connector
  +-- one outlined contraction + target facts
        -> schedule.plan (block geometry, storage bases, issue order)
        -> checked counted command construction
        -> commands.mlir (SCF loops, Arith indices, Func command calls)
        -> target emitter -> linked executable
        -> independent reference and command trace
```

`schedule.commands` builds and checks a `CommandSchedule` for a placed
dispatch. It models counted loops, command operands, storage and completion.
`schedule.machine` models the hardware resources used to check that schedule.
The authoring input is `schedule.plan`, and the native emitter consumes
`commands.mlir`. Receipts save `command-plan.txt` so Merlin can replay the
SCF bridge. Numerical and command checks run on the linked program.
[Counted schedules](../src/merlin/compiler/schedule/commands/ir.py) · [SCF lowering and replay](../lib/transformations/target/common/loops/scf_commands.py)

The registered scheduling operations have compiler consumers. SCF supplies
branches and loops in program schedules. Use the Gemmini
standalone experiments to compare one scheduling decision, a frozen rule on
fresh inputs, and agent authoring as distinct results. [Gemmini experiments](../examples/designs/gemmini/experiments/compiler/scheduling.md) · [Notebook 05](../examples/tutorials/05-scheduling-dialect.ipynb)

A generated xDSL compiler can declare `commands,isa` as its device levels.
The `commands` level contains one SCF routine per outlined raw matrix
product. Target passes run in the order declared in
`dialect/transforms/pipeline.json`. Library entries run by name and custom
passes produce the same checked IR. The checker follows each load to its
consumer and each K contribution to a stored output. It binds the result
to the typed buffers of the verified host graph. Inside the compiler
sandbox the conversion reads a portable snapshot of the selected design.

The maintained Gemmini mixed compiler can apply the command-stage pass
sequence to eligible raw products within a model. The other regions use
the selected convolution, readout, or host lowering. The build publishes
the checked command stages and the linked native object. The supported
command-stage scope is static rank-two signed INT8 products with raw
INT32 results and an addressable accumulator.

The backend can replay those routines inside a linked program on pinned
functional Spike. The checker uses the selected target encodings to derive
the expected instructions, resolves pointer offsets against the actual call
arguments, and compares loads, products, stores and fences inside the
completed timing window. For a branch or loop, it evaluates the placed
program with the supplied inputs to determine the call order and count.
The command replay and the numerical reference cover separate properties.
[Gemmini replay in Notebook 05](../examples/tutorials/05-scheduling-dialect.ipynb)

## Development and release gates

```text
prepare, freeze inputs and qualify seed
                  |
      author explores visible cases
       |                         |
    CCA evidence          schedule + pass catalog
       |                         |
       +---- reusable compiler policy
                         |
          exact outputs, legal calls and completion
                         |
          compare paired pinned timing and command counts
                         |
             freeze compiler, open held-out cases
                         |
             complete block and whole-program replays
```

Each trial begins from the same functional snapshot. The author works with visible inputs and may change the compiler's passes and policy. Development runs check the candidate's output against the independent reference before scoring a speedup. The evaluator freezes the selected compiler revision before opening held-out tensors or whole-program prompts. The final artifacts carry the compiler digest and the chosen passes. A normal compilation applies that policy to each new input graph.

CCA evidence helps explain opportunities such as retaining a weight or staging newly exposed convolution rows. A command witness gives the compiler author an address, lifetime and consumer to inspect. That witness motivates a rule whose legality still depends on the current graph, selected numerical contract, and declared resources. When those premises change, review the refusal and the verified fallback alongside faster cases.

### Verify a CCA citation

A successful broker `cca_analyze` call prints a citation for each suggested compiler family. Keep the citation with the compiler policy's source location and the pass or executed-command receipt. An evaluator can verify what the author received against the retained `analysis.json` and the evaluator-owned `broker/author.jsonl`:

```sh
merlin cca verify-citation "$ANALYSIS_JSON" --broker-log "$AUTHOR_LOG" --citation "$CITATION"
```

The citation identifies the input lift, expert evidence and exact hint row. It records whether the expert catalog came from the run's bindings. It establishes the observation shown to the author. Candidate legality, changed-shape coverage and paired performance still come from the compiler and grading checks.

Use `merlin cca explore` for branches on unknown values. It records each
chosen direction, then reuses the resulting constraint when a later branch
compares the same values. Exact register copies preserve their identity.
A new load creates a fresh identity. Indirect jumps on unknown addresses stop
the lift. An execution trace establishes which path actually ran.

`merlin cca analyze` accepts `--transfer --destination-spec SPEC
--destination-program PREPARED_MLIR` with a lift from another target as expert
evidence. The expert contributes a data-movement hypothesis and its supporting
command events. Merlin discovers destination candidates using the local IR
and spec. The citation binds both stages, and an empty candidate list records
that the destination compiler could not admit the requested family.

### Check the algebra behind a candidate

Equality saturation can enumerate guarded variants of an ordered reduction, readout or layout while preserving the live result tuple. For example, mapping the same ordered dot over concatenated independent rows gives the concatenation of the original outputs. The arithmetic proof quantifies over the rows and weights. The physical schedule still has to show which input pointer supplies each row, where each result is stored and when all those stores complete. Check these layers with the emitted MLIR proof and a numerical and command replay of the linked object. [Row laws](../src/merlin/compiler/discovery/proofs/Dispatch.lean) · [Typed equality rewrites](equality-saturation.md) · [Translation-validation procedure](oot-repository-format.md)

### Inspect a reusable strategy

`merlin lib transforms SPEC --strategies systolic` lists the reviewed entry points, their required inputs, source digests, and refusal routes. The shared RHS panel strategy proves a full reduction for each output panel and emits a counted loop plus its remainder. The backend supplies the address encoder, storage layout, arithmetic contract, and completion law. A target with only synchronous completion may qualify the schedule and still run faster with its original policy. Inspect the emitted code and count both operand loads and completion fences before selecting it.

The joined-row strategy uses a different decomposition. If the live rows of several
raw contractions fit one M tile and all share the same RHS, the compiler calculates
one physical tile. It projects each activation and result range back to its original
pointer. That preserves the independent result ports and avoids host
concatenation. Full-K storage, independent buffers, partial-row transfers and
ordered completion all require evidence. The Gemmini emitter keeps stream as its
default and falls back to stream when the requested joined-row strategy does not
qualify. [Joined-row contract](../lib/transformations/target/systolic/shared_operands/row_join.py)

An adjacent connected dispatch group can return an intermediate to the host
while using the same value internally. Its ABI lists exported results in
producer and result order. A result used exclusively within the group can
remain local if the target lowering proves its storage and completion. A
host operation between two dispatches closes the group. Set `placement.conditional`
to `true` to consider contraction and elementwise mappings inside `scf.if`.
Current schedule artifacts preserve the predicate and ordered yields with
upstream `scf.if` and record typed captures on the source-bound graph.
The host compiler reserves separate static output storage and keeps each call in
its owning branch. The command replay monitors every declared symbol and checks
the path against the reference interpreter on the invocation's input. A group
can occupy one branch block or the entry block. A value yielded by the branch
stays in the group ABI even when another member consumes it. Group receipts
name the branch path and use its local SSA ports. Supply the exact harness
inputs to trace a conditional group and check the taken call sequence,
including an empty sequence for a branch with no group.

Atlas's whole-tensor BF16 quantizer uses separate SSA results for the raw
E4M3 bytes and the signed exponent. Its portable body reduces finite
magnitudes in Linalg, computes the exponent in integer arithmetic, and
broadcasts the bounded pack shift into a second Linalg region. The normal
host compiler executes both results against the authored PyTorch operator.
The paired-result matcher compares the actual typed SSA edges after removing
provenance and interning equal constants. The Atlas backend uses that match to
compile an isolated full-tile quantizer to a checked native image. Penguin
checks both output buffers and the zero padding in the exponent's DMA prefix.
A connected image must also prove that codes and the original exponent reach
the same MXU consumer, with independent buffer lifetimes and restoration after
the last reduction. [Quantization walkthrough](../examples/tutorials/01a-nums-to-torchao.ipynb)

Run `merlin schedule program PLACED --group 0 --group 1 --group-ports` to inspect
the selected group's input, exported and private value ports and their
completion boundary. Add `--group-candidates` to list bounded, structurally
legal groups, including parallel producers connected by a later consumer.
The backend still checks its physical storage and completion rules before
using a group. Dispatch indices are lexical
across the program. The group path identifies the block that owns those ports.

Set `placement.loops` to `true` to consider a raw rank-two contraction in a
host-driven `scf.for`. The schedule binds the original index bounds and
step, scalar initial values and yields, and typed captures. The call takes
invariant matrices borrowed from the entry and writes one static scratch
buffer. Every reader extracts a scalar after the call in the same block, so
subsequent iterations can reuse the buffer. Data-dependent `scf.if` decisions
inside the loop stay with the host. Replay compares the full ordered symbol
sequence, including repeated calls, and checks every observed call's commands
and completion.

`placement.tensor_loops` enables one dense matrix carry whose initializer
is borrowed from the entry. Merlin copies the initializer into an owned
buffer. A pure elementwise transformation of the current carry fills
private input staging and a raw contraction writes a separate output.
The host copies that output to the carry after synchronous completion.
An optional conditional chooses between the full update and the same
unchanged carry. The schedule records the owned port and keeps the original
SSA order. Other tensor recurrences, live loop-local allocations, and nested
loops stay on the host. The maintained Gemmini mixed compiler qualifies the
native form. The maintained generated Gemmini raw DIM16 provider can also
project each verified site into a separate tile function and lower it through
ISA and LLVM. It returns the standard host graph and distinct device symbols
via the OOT compiler contract. Dispatch grouping stays within one nonrepeated
block. Automatic timing search and tile residency use unconditional schedules.

When a target cannot implement the raw signed product, native host compilation
can use the same ownership proof and lower the original contraction into the
separate output buffer. The host rewrite retains its arithmetic and the
loop's typed backedge. If ownership cannot be proven, stock host lowering
receives the original recurrence unchanged.

## Schedule a transfer region

`merlin schedule dma INPUT --pipeline --external-buffers-disjoint --out DIR`
uses the stock Affine transfer pipeline. The compiler lowers the result to
SCF and MemRef and checks every bounded byte interval and matching tag.
For bounded SCF input, `--overlap` tries Merlin's local rewrite after stock
`--lower-affine`. It moves an independent load ahead of an earlier wait
after checking transfer ranges and their dependencies with scalar accesses.
The search checks up to 16 candidates in lexical order. It continues after a
conflict and records each refusal before the selected overlap. If no candidate
passes, the compiler preserves source order.
With `--host`, Merlin realizes the checked copies synchronously.

The Atlas OOT consumes the same SCF and MemRef IR, allocates aligned VMEM
buffers and binds each live tag to a hardware DMA channel. It verifies the
raw image against the Atlas ISA and CIRCT-derived row and channel effects.
The scheduling notebook shows serial and rewritten IR and executed commands
under two transfer geometries, plus an overlap across wrapping i32 work.

Atlas also uses the schedule's SSA edges to inspect a captured chain of
matrix and vector operations. The input's ordinary Linalg specifies the
exact BF16 sign test and E4M3 packing. Merlin matches the full lane body to
a declared mapping. The backend places and times the device operations,
returns any externally visible intermediate with its declared type, and
checks the scale register at the native pack instruction.

[Program walkthrough](../examples/tutorials/05-scheduling-dialect.ipynb) · [Pass walkthrough](../examples/tutorials/06-transformations-lib.ipynb) · [CCA walkthrough](../examples/tutorials/07-cca.ipynb)

The Gemmini walkthrough follows one held-out INT8 contraction from its Linalg
and placed call to the linked executable. It checks the program schedule against
the source, rechecks the backend's counted SCF command receipt, and verifies the
executed operands and timing window separately. The same walkthrough runs stock
Affine and MemRef DMA, Transform and Bufferization, and the CPU Async and Shard
examples. Gemmini's OOT also lowers a bounded MemRef transfer region for
contiguous, aligned INT8 rows from host memory through scratchpad. The
lowerer uses the verified byte spans and translates each MemRef wait to a
full platform fence. Functional replay checks the native operands, and
gsim checks the same linked executable. Annotated Spike currently
declines timing for scratchpad readout. The OOT exposes this transfer
path separately from normal model placement. General Gemmini MemRef DMA
and hardware completion across dispatches still require a broader contract.

### Convolutions, biases and scaled output in the shared command pipeline

A generated commands compiler accepts raw `i32` products, and products and whole convolutions that end in a bias, a
scale and a ReLU. Merlin tries each form on the design before it writes the manifest, so a design without a scaled store
gets a compiler that does not claim one.

```sh
merlin oot new out/commands --target gemmini --flavor xdsl \
  --levels commands,isa --input merlin.placed --design examples/designs/gemmini/spec
merlin oot run out/commands --families dispatch_scale,dispatch_bias_relu_scale \
  --count 6 --seed 117 --max-dim 45 --fidelity cycle-approx \
  --design examples/designs/gemmini --keep --out out/checks
```

One planner, `lib/transformations/target/systolic/dense/windows.py`, covers all of these. A convolution is a sum of
matrix products, one per tap of its window. A matrix product is a window with one tap. For a 3x3 window the plan is:

```text
for a block of output positions, for a block of filters:
    for each channel tile:
        load it for every pixel the block reads
        for each of the 9 taps:
            load the tap's weights
            for each filter tile: hold its weights, stream every pixel under this tap past them, adding to the sums
    store the sums, scaled and clamped
```

An operand that several blocks share is loaded once, before them. `dense.overlap_loads` issues each load inside a block
one step earlier, so it runs while the unit computes the step before.

When a plan has several blocks, neighbouring blocks may use different halves of the sum rows, and of the image rows when
each block loads its own. The unit then stores block 1 and loads block 3 while it computes block 2:

```text
compute, compute, store part of block 1, compute, compute, load part of block 3, compute, ...
```

The planner reads the tile, the two local memories and the transfer limits from the design. Every row of a transfer is a
request to memory, so wide rows cost less: on the FPGA, moving the same bytes in rows of 64 instead of 16 took 31% fewer
cycles for loads and 42% fewer for stores. A window of one tap keeps neighbouring filter tiles a tile's rows apart, so
that one store writes several.

The planner estimates the cycles of every block that fits and picks the fastest. For each block it takes the longer of
the products and the transfers that overlap them, and adds a quarter of those transfers, which is about what still
waits. On 53 plans of 14 ResNet-50 layers and two large products, the estimate was within 16% of the timing model. For
each ResNet-50 layer it picked the fastest plan measured or one within 5% of it. For a 196x2304x256 product it picked one
18% slower than the best: loads and products that use the same memory bank delay each other, which it does not count.

Pixels outside the image are zero, so a tap skips them. A bias is loaded into the sums before the first product. Each
output column may have its own scale when one store covers columns of one scale only.

Merlin replays the final schedule and checks that every pixel under every tap reaches the right sum exactly once. The
bias, scale and ReLU come from the placed program, so a schedule cannot change them.

A sum of two byte tensors, such as a residual addition, needs no product. It runs on any unit whose loads can add to
the memory that holds the partial sums. `lib/transformations/target/systolic/elementwise/sums.py` plans it:

```text
for each part of the tensors that fits the memory:
    load a, widening bytes and setting the rows     (with an offset: set the rows to it, and add a below)
    fence                                           (only if the data mover may finish loads in any order)
    load b, adding to the same rows; store them saturated to bytes
```

A generated compiler accepts `dispatch_elementwise` when the design declares a `saturating_sum`. Merlin replays the
schedule and checks that each row holds the same bytes of both operands, once, before it is stored.

`elementwise/pools.py` plans a byte maximum pool the same way, for a unit whose stores can take the maximum over a window of rows
(`max_pool`). It fills the pixels outside the image with the lowest byte, loads the others, and stores blocks as large as one store may
read. Blocks take turns in the memory's banks. Merlin checks that every window holds exactly its pixels.

The planner refuses a design or a shape it cannot serve and says why: a unit that keeps its sums inside, no block that
fits, or an output that reads no pixel and has no bias to start its sum.

## Relationship to other scheduling systems

| System | Useful abstraction | Role in a Merlin compiler |
| --- | --- | --- |
| MLIR Affine | Affine bounds, integer sets, memory access maps, and tagged DMA completion. | Use affine reasoning for loop and storage accesses inside a region, such as deriving the input-row frontier of a strided convolution. [Affine reference](https://mlir.llvm.org/docs/Dialects/Affine/) |
| MLIR Transform | Handles to payload operations and composable transformations. | An OOT can use it to implement passes on the payload. Merlin's program schedule binds the resulting placement to the host and device ABI. [Transform reference](https://mlir.llvm.org/docs/Dialects/Transform/) |
| MLIR SCF and MemRef | Counted loops, loop-carried SSA values, storage layouts and tagged DMA. | Run the upstream Affine transfer pipeline with `merlin schedule dma` to check bounded lifetimes on the lowered loops. The optional host conversion produces executable, synchronous copies. A physical device realization supplies its own address and completion mapping. [Executed example](../examples/tutorials/05-scheduling-dialect.ipynb) |
| MLIR Bufferization | Map tensor values to buffer views and reuse storage where in-place bufferization is legal. | Verify the hardware address space, physical ranges and ownership at target lowering. [Scheduling walkthrough](../examples/tutorials/05-scheduling-dialect.ipynb) |
| MLIR Async | Use token and value dependencies to order tasks. | Bind device-facing completion to a qualified platform event and validate queue depth, visibility and storage lifetime. The walkthrough executes the CPU Async runtime. [Runtime bindings](runtime.md) |
| MLIR Shard | Partition independent work or introduce collective communication across a mesh. | The walkthrough checks two compiled local tiles and runs a separate all-reduce using stock Shard-to-MPI lowering and two MPICH processes. An accelerator mesh needs a platform adapter for its transport and placement. [Scheduling walkthrough](../examples/tutorials/05-scheduling-dialect.ipynb) |
| Exo 2 | Schedule libraries that locate, inspect, and transform a procedure through cursors and checked primitives. | Reuse the idea of small, composable transformations with documented obligations. An Exo binary can supply a CCA witness for a lowering strategy. [Exo 2 paper](https://arxiv.org/abs/2411.07211) |
| Merlin | Typed placement of a complete entry with host effects, every live result, and the device completion boundary. | Route each region to a normal lowering. Use counted schedules and resource checks to implement eligible device regions. Check the bound host graph and the linked executable. |

For a rolling convolution, the affine window gives each output row's required input rows. The schedule computes the difference between two adjacent live row sets, stages only the new rows, and checks an overwrite against outstanding reads. A target supplies the physical row layout, access stride, and completion semantics. Changing the stride, padding, row capacity or numerical contract can select a different family or the materialized fallback. A timing result can then distinguish fewer loads from faster execution.

Run `merlin schedule rolling PLACED ROLLING_MLIR --compile-record MIXED_JSON --dispatch INDEX` to repeat the symbolic row, storage, and ordering checks on emitted rolling MLIR. The verifier checks the source digest, selected call and geometry. Its result lists the storage and completion premises that the backend and the binary replay must establish.

Gemmini's native `compiler.trace_commands --rolling` checks those premises for a single unconditional convolution. Merlin interprets the verified SCF row stages, read consumers, and completion effects, reconstructs the host binding, and replays the timed executable with pinned functional Spike. The backend independently checks the executed image, weight and bias addresses, local rows, tile extents, accumulator readout, and fences against those effects. Its integration run includes raw and biased INT8 windows, grouped and ungrouped staging, and a one-byte image-address mutation that must fail. This evidence covers synchronous RoCC execution. See the [Gemmini integration walkthrough](https://github.com/ucb-bar/gemmini-mlir).

Gemmini's opt-in convolution tuning compiles admissible choices for the current placed program and compares them against the same independent inputs and goldens. Each rolling trial uses the same physical verifier on the traced commands before entering the timing comparison. The selector pairs the timing runs and confirms a proposed choice in fresh runs. Its receipt pins the input, engine and selected object. Apply the same procedure to a new program before using a measured preference for its schedule. [Paired choice API](../src/merlin/compiler/placement/experiment.py) · [Transform walkthrough](../examples/tutorials/06-transformations-lib.ipynb)

## Run a focused comparison

The optimization pilot compares the compiler tools with the existing dispatch workflow and withholds expert inputs. The scheduling smoke gives both arms the transformation library and varies the schedule and lowering broker grants. The transformation discovery smoke shares the library source, schedule and lowering tools, and varies access to the catalog action. The CCA pilot holds the compiler tools and licensed expert sources fixed and varies the lifting and analysis grant. Each pair uses one functional seed and identical timing cases in both arms. Repeat the experiments before estimating an average effect. [Optimization study](../examples/designs/gemmini/experiments/compiler/optimization-pilot.yaml) · [Scheduling smoke](../examples/designs/gemmini/experiments/compiler/schedule-smoke.yaml) · [Transformation discovery smoke](../examples/designs/gemmini/experiments/compiler/study-transformations-smoke.json) · [CCA smoke](../examples/designs/gemmini/experiments/compiler/study-cca-smoke.json)

Prepare each study with `merlin agent prepare STUDY --out PREPARATION` and its declared inputs. Use the same captured tests, qualified timing baselines, pinned engine and CPU limit in all arms. If the compiler uses CMake, configure `MLIR_DIR` or `MERLIN_MLIR_INSTALL` to an installation readable by the author. Preflight runs CMake under the author profile. The grader opens each generated compiler case in its own scratch directory while keeping the surrounding archive hidden.

For captures that grade a whole program against saved PyTorch outputs, run `merlin verify "$bundle" --require-unanchored --json "$receipt"` before timing. An anchored check can isolate a rounding difference near an INT8 threshold. The unanchored result checks whether that difference changes the complete program output beyond the published tolerance.

For a staged continuation, set `qualify_seed_before_authoring` in the study config to measure the supplied compiler on the selection tiers before starting each arm's authoring clock. The seed grades serve the brief, case assignment and candidate selection. The run reports seed qualification time separately. Resume keeps the recorded deadline, and a simulator error during qualification leaves the authoring budget unopened.

For a new tool grant or machine, use each arm's configured Codex session to call `development_witness`, `development_replay`, and `development_result` on the same staged public case. Require the intended input and result ABI, exact outputs, the pinned engine in `match` state, a completed counter window, and the expected command trace. This exercises the broker's simulator environment as well as the grader's. Keep the preflight transcripts outside the author workspace.

```sh
merlin agent study "$study" --out "$results" --prepared-inputs "$prep" \
    --continue-from "$functional_run" functional --plan
merlin agent study "$study" --out "$results" --prepared-inputs "$prep" \
    --continue-from "$functional_run" functional
merlin agent study "$study" --out "$results" --prepared-inputs "$prep" --evaluate-frozen
```

Inspect `results.json`, each arm's `stages.json`, broker records and per-case grading receipts. Compare time to first verified improvement, accepted compiler revisions, complete timed coverage, and paired cycles. A frozen timeout remains visible beside the promoted development result.

The shared-projection development panel derives a three-tile reduction with a tail and a second probe that crosses the accumulator capacity. `development_replay` reports the engine's scoped command totals separately from the traced loads from the actual weight buffer and fences in the call. A retained-weight policy can reuse the same number of loads and lose cycles by draining after each partial reduction. Review both shapes before promoting the policy.

The spatial development panel also retains an application's convolution reduction while reducing its spatial extent. A separate witness crosses the number of full-filter weight tiles that fit after reserving the live activation tile. A compiler can exercise both the streaming and bounded-residency paths with independent input bytes before grading the larger application case.

The matched direct-convolution study varies the schedule broker grant and
withholds CCA from both arms. It checks the assigned convolution against the
same qualified timing baseline and requires executed direct-convolution
evidence. The shared-projection study answers a separate performance question
under the same functional seed. [Direct-convolution study](../examples/designs/gemmini/experiments/compiler/schedule-convolution.yaml) · [Shared-projection study](../examples/designs/gemmini/experiments/compiler/schedule-shared-projections.yaml)

If a compiler passes every numerical and execution check and misses only the per-case speed floor, the run retains its paired ratio for ranking the review snapshot. Promotion still requires every floor to pass.

Use `merlin oot sections grade` on captured connected blocks for fast development comparisons. Match the capture and engine across candidates and use several occurrences when weights or recurrent inputs differ. Each section has its own initial cache and device state and can cut a fusion edge. Use the complete linked model for the final cycle result.

## Acceptance cases

| Scope | What to verify |
|---|---|
| Expert lift | Provenance, command and operand agreement on a traced invocation, explicit path and effect gaps, and at least one actionable observation tied to a pass. |
| Kernel and region | Independent exact outputs; legal schedules below, at and above storage and transfer boundaries; actual operand and completion evidence; paired cycles for convolution and shared projections. |
| Connected block | All live results and host effects survive; selected policy generalizes to new shapes; exact outputs and measured transfers accompany the block timing. |
| Full model | Compile one invocation or stateful phase with the same policy, measure it and attribute host/device work. Report recipe quality against the floating source separately from compiler execution against the selected recipe. |
| Cross-target | Port topology and numeric checks through a target adapter. Show capacity and layout changes altering decisions without input-specific tuning, and record unavailable facts or unsupported mappings. |

Use the same target's complete session for any end-to-end cycle comparison.
The receipt binds the target model, linked executable and observed counter
window. Match the independent numerical result to the same executable.
Instruction counts from functional Spike help isolate host lowering.
A bounded Annotated Spike trace can explain a refusal or show device effects
before the end of a replay. A complete replay supplies the modeled cycle
total, and an RTL or FPGA run supplies hardware-calibration evidence for its
own scope. Keep the launched engine pin and scope in each published result.
[Whole-model walkthrough](../examples/tutorials/09-full-model-compilation.ipynb) · [Runtime evidence](../examples/tutorials/10-runtime-and-execution.ipynb)

[Gemmini paper and full-model protocol](../examples/designs/gemmini/experiments/compiler/paper-comparison.md)

## Reuse evidence and measured schedule preferences

Instruction lifting and native command grading share checked strided byte
footprints and local tile extents. Schedule storage checks use the same
local tile bounds. The scheduler loads the target command binding directly
against the ISA and RTL facts. A channel wait must match a qualified
producer on the same ISA-encodable channel. Unknown completion scope
prevents a completion proof.

Use `merlin cca explore` to bound the number of speculative replays, the number
of branch assumptions per path, and steps per replay. Each path records the
branch visit assumed. Unknown indirect jump targets stop the walk.
`merlin cca analyze --transfer` compares effect patterns between different
spec digests. Pass `--destination-spec` and `--destination-program` to check
for applicable candidates in the destination program. The report records
that program independently of the compared machine code. Normal discovery
and the backend still establish legality for any selected candidate.

The Gemmini mixed compiler can use an opt-in frozen convolution policy.
Train the policy with paired development captures using
`--tune-convolution INPUTS_NPZ GOLDENS_NPZ`. Retain a preference only where
independent captures under the same pinned runner and implementation
confirm the same improvement and meet the selected margin. Freeze those
receipts with `python -m conversion.input_to_matrix.convolution_policy`.
Compile a new capture with `--convolution direct_overlap --convolution-policy
POLICY.json` or use the matched drained baseline `direct`. The physical
lowerer checks the selected strategy and falls back to the caller's direct
baseline when its obligations fail. Each compilation records the preference
and realized schedule.

For a single raw INT8 dispatch, the Gemmini backend can also consume a
frozen panel preference via `--dense-panel-policy POLICY.json`. The policy
keys off semantic types, tile counts, tails, resource geometry and
implementation identity. A matching preference still passes the base
planner's fresh storage, arithmetic and completion checks. [Policy and replay](../examples/tutorials/05-scheduling-dialect.ipynb)
