# Connected MLP: 45.61% useful MAC utilization and FPGA reproduction

## Provenance and exact scope

The result was committed in the compiler-tuning Merlin task at
`71482478d34cda0044a889ba8bb1ea825b90c79c`, November 11, 2026,
19:34:23 Pacific. Evidence root:
`/scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111/merlin/examples/atlas/whole-model/`.

`CONNECTED_MLP_RESIDENT_ACTIVATION_RESULTS.md` describes the work. Under
`fixtures/quantized_chain_mlp_layer0_resident_interleaved/`, the exact
`compiler_prefetch_manifest.json`, `compiler_prefetch_model_receipt.json`
and `compiler_schedule_ablation.json` bind source, compiler, per-image
hashes, two model seeds and final exact output. Atlas-MLIR revision is
`2e99219a18a8c18b1220e6cdbde40f49ff6c7eb6`; Merlin one-flag adapter
revision is `6b020ed2df4bddcfd0c4bb1bcb1ce145b63c0328`.

This is the first 32 rows of the first-flow expert layer-0 MLP, producing
all 2048 gate/up hidden channels and then one 32-column down-projection
output tile using all 2048 hidden channels. It is a connected source tile,
not the whole MLP output or whole SmolVLA. Source data follows the pinned
302-Linear TorchAO quantization chain; quantization ID is
`d7d39a3e531496b9fcc3c94bf52dad952854ec839e6a152756e1e2335b597ce6`.

The 66 compiled programs consist of one activation prepack, 64 producer
programs (gate/up plus SiLU-times-up), and one complete-K down output tile.
All intermediate numerical values stay on Atlas. Only immutable weights
are uploaded between halted/drained phases. Largest image is 6196 bytes,
all VMEM addresses fit 1MiB, and there are zero Atlas DMA instructions.

## Arithmetic and measured interval

    gate MACs = 32*2048*720 = 47,185,920
    up MACs   = 32*2048*720 = 47,185,920
    down MACs = 32*32*2048  =  2,097,152
    useful MACs           = 96,468,992

    summed DBG1 cycles = 3290 + 64*3034 + 9106 = 206,572
    useful MAC/cycle   = 96,468,992/206,572    = 466.999
    MXU0 MAC utilization = 96,468,992/(1024*206,572) = 45.6054%

The denominator includes the prepack, SiLU-related work, loads/stores and
delays within all 66 kernel windows. It excludes program uploads/reloads,
host launch gaps, initial 94,208 operand bytes and 3,033,088 between-phase
immutable weight bytes. It is therefore program-only compute utilization.
If reporting installed dual-MXU capacity, divide by 2048 instead: 22.8027%.
MXU1 does not perform the useful contractions in this schedule.

Both model seeds 317/719 checked full 1MiB VMEM after each phase/upload
against independent ordered arithmetic oracles. Final BF16 output SHA is
`9f1054517ff6874203ee6d34bb42fcf6984b9d32e77aa755457bb2653ce53fc1`.
Model source is `74982e7c68bd28ba6505b4df37290f198102ccce`.

## Why it improved

| Compilation/phase choice | Sum DBG1 | Useful MXU0 MAC utilization |
| --- | ---: | ---: |
| Repeated BF16 activation pack in each producer | 476,370 | 19.78% |
| Resident prepack plus interleaved gate/up virtual source | 251,098 | 37.52% |
| Same source, compiler precise resident-slot scheduling | 245,100 | 38.44% |
| Same source, precise slots plus compiler next-weight prefetch | 206,572 | 45.61% |

Prepack eliminates repeated conversion of the same activations. Gate/up
interleaving reuses a loaded activation across the two projections.
Atlas-MLIR proves disjoint resident spans and schedules their restores/saves;
its prefetch optimization uses the second MXU0 weight slot for the next
same-activation contraction. Each producer has 69 VLOADs, 46 weight pushes
and 46 matmuls, with no accumulator spills. The final two scheduling rows
are a compiler-pass comparison on identical virtual source IR.

Phase partition, prepack insertion and initial gate/up interleave are
generator-selected. Atlas-MLIR owns intra-image scheduling, allocation and
machine lowering. This result does not establish that full graph compilation
automatically discovers the best 66-phase plan.

## Physical U250 reproduction gates

The current U250 full-gate experiment is a distinct M50*2048*720 projection,
around 19.71% useful MAC utilization. Its output/occupancy proof is useful
infrastructure; it is not a physical replication of the 45.61% connected MLP.

The FireSim track is auditing the exact compiler-prefetch packet for:

1. All 66 program hashes and compiler C00/DBG1 profile markers.
2. Source-bound initial state, immutable upload spans, exact pre/post state
   for every phase and independent final output.
3. A profiled prepack plus first-producer physical prefix with retained VMEM.
4. The complete 66-phase physical sequence after the prefix passes.

All 66 SHA-pinned programs have been located in the compiler task's
`.tmp/chain-mlp-prefetch-pass-compiled/`; prepack, producer0 and down each
contain exactly two C00 reads. Their model DBG1/C01 pairs are
3290/487, 3034/418 and 9106/1548. The initial source staging hash was
independently matched to the compiler-prefetch model prelaunch state.
The first physical prefix target is 6324 DBG1 cycles and 905 C01 for
prepack plus producer0, with four C00 markers. Full66 needs 132 markers.

For resident parity, host weight uploads are outside the kernel ROI and must
be timed separately. Compare each target DBG1/C01 and output, then sum
useful MACs/cycles. A match to 206,572 cycles would reproduce 45.6054% MAC
utilization on U250; the actual physical value is unmeasured at this
checkpoint. Other resident programs have shown exact model/U250 cycle
parity, which motivates this test but does not prove its outcome.

A separate compiler-generated streamed variant must include actual Atlas
DMA through DDR3 in its workload interval. The resident 45.61% does not
predict that variant's utilization or end-to-end layer latency. Use the
25-event observer for observed DMA requests/responses once its bitstream is
qualified; keep static source traffic and observed physical traffic distinct.

Subsequent physical result: U250 queue 4059 passed all 66 program outputs and
every 1MiB VMEM word after each phase. DBG1=206572, C01=28779, 132 markers;
corrected bins=[5961,147677,0,0,37027,15907,0,0]. Useful MXU0 MAC utilization
is therefore physically reproduced at 45.6054%. RTL computeBusy 79.19%,
VPU 25.62% and overlap 7.70% remain distinct metrics. Host staged 4517556 bytes,
Rocket staging-write mcycle 26100212, excluded from the kernel ROI. Receipt is
tracked in Chipyard commit 371496ef under
`docs/atlas-firesim-u250-evidence/connected-mlp-prefetch/physical-full66-receipt.json`.
The target HTIF timeout after successful UART remains a separate unresolved
host-control issue. All previously described physical-prefix gates passed.

## Attainable-bound analysis

An activation-sharing group is an analytical reuse group of output-channel
contractions that use the same input A. It is not a batch, a set of heads,
or a hardware mode. For this fixture, gate and up share the exact packed
activation representation and scale policy. Each output contraction
produces one 32-column block for the same 32 source rows over all 720 K values.
Conceptually, for common A[32,720] and distinct Wj[720,32]:

    G0 = A * W_gate0, U0 = A * W_up0                   q=2
    G0, U0, G1, U1 = A * [W_gate0,W_up0,W_gate1,W_up1] q=4

The second line means two gate blocks plus two up blocks, using distinct
weights and producing distinct output channels (the bracket concatenates
weight blocks). q=4 covers 64 gate and 64 up channels; q=8 covers 128 of
each. An ideal group loads the common A panel
once instead of once per output pair, while each distinct weight panel
still has to be loaded. Over all 23 K panels, current q=2 needs 23 A+46 W
loads per producer. q=4 would need 23 A+92 W per group, versus 46 A+92 W
for two independent current producers. It saves activation loads, not
required matrix arithmetic. The compiler must prove sharing legality,
numerical representation, liveness, bank accesses and dependencies.

The ideal arithmetic-only floor is 96,468,992/1024 = 94,208 cycles.
Consequently 70% useful MAC requires at most 134,582 whole cycles and 80%
requires at most 117,760 cycles, while retaining the same useful work.

A valid lower bound must also account for load/issue resources, pipeline
fill/drain, weight and accumulator capacity, dependent VPU work, stores and
memory traffic. In steady state use max(resource service demands), not a
sum of demands that can overlap; only add phases or dependencies that cannot
overlap. Satisfying all lower bounds is necessary, not proof of an achievable
schedule.

The previous companion report's 155,994-cycle/60.39% decomposition bound
uses the old 5576-cycle prepack, counts 69 full start gaps for 69 loads,
and treats 32 transfer beats as an initiation interval. It is superseded
by the RTL issue-path analysis: a VLOAD streams 32 lines of 32 bytes, but
issue/drain/writeback blocks the load path for a **35-cycle legal issue
interval**. Source audit: `LSU.scala` SHA prefix `3d67953a` lines193-203
and239-284; compiler `AtlasTiming.cpp` SHA prefix `3121a01b` lines42-52
and552-569. This is an additional actual issue constraint beyond raw data
bandwidth.

There are 69 VLOADs per producer, hence at least 68 start-to-start gaps:

    T_producer >= 68*35 = 2380 cycles   [conservative start-gap bound]
    T_total >= 3290 + 64*2380 + 9106 = 164716 cycles
    U_MAC0 <= 94208/164716 = 57.19%

The total bound holds while retaining the current prepack/down binaries,
producer VLOAD count and per-image execution decomposition, with all loads
inside the measured interval. It is not a global hardware ceiling. Full
load service and other operations can strengthen it. In particular a
complete 69*35 service assumption gives 166956 cycles/56.43%, but requires
the final load/drain endpoint to be charged within the same ROI; preserve
the more conservative start-gap result until endpoint semantics are proven.
Thus 70-80% cannot be obtained merely by reordering this fixed load stream.

For an idealized long stream of q output contractions sharing an A tile
per K panel, each panel requires one A load and q weight loads. Assuming
those are the same FP8 VLOAD path and excluding all extra costs:

    issued MACs per K panel = q*32^3
    load service per panel = (q+1)*35 cycles
    useful K fraction = 720/736
    U_load <= (720/736)*(32/35)*q/(q+1)

| Shared-A output contractions q | Conditional load-only useful MAC ceiling |
| --- | ---: |
| 2 (current gate/up pair) | 59.63% |
| 4 | 71.55% |
| 6 | 76.66% |
| 8 | 79.50% |
| 10 | 81.31% |

These are necessary load-resource limits, not achievable schedules. They
omit pushes, compute fill/drain, pops/stores, VPU dependencies and scalar
issue. Holding q partial accumulators also exceeds MXU0's two accumulator
slots when q>2, introducing spills or requiring a different loop order.
A separate candidate is retaining all 23 activation panels in the 32-entry
FP8 register file and completing output pairs sequentially; this may avoid
q live accumulators but its register/VMEM/issue legality remains under audit.
The selected compiler must prove any new residency and register allocation;
these formulas alone do not establish performance.

The per-producer q table is not the whole connected workload ceiling. Across
all 128 output contractions (64 gate plus 64 up), 23 weight panels each give
2944 weight VLOADs. With grouped activation reuse, activation VLOADs are
23*ceil(128/q). Keeping current prepack/down programs gives the following
conditional full-service bound:

    T >= 3290 + 9106 + 35*(2944 + 23*ceil(128/q))
    U_MAC0 <= 94208/T

| q per activation-sharing group | Load-service floor plus fixed phases | Whole connected tile MAC upper bound |
| --- | ---: | ---: |
| 4 | 141,196 cycles | 66.72% |
| 6 | 133,146 cycles | 70.76% |
| 8 | 128,316 cycles | 73.42% |
| 32 | 118,656 cycles | 79.40% |
| 64 | 117,046 cycles | 80.49%, but one-bank weight residency fails |

The q6 candidate has only about 1436 cycles of slack for all remaining
non-overlapped work before missing 70%; q8 has about 6266. These are small
budgets, so they are reasons to investigate compiler schedules, not credible
achieved 70% forecasts. q64 weights alone require 64*23*1024=1,507,328 bytes,
which exceeds 1MiB before activation/output state. Therefore this particular
one-image, one-resident-weight-bank grouping cannot deliver 80% under these
premises. A DRAM-streamed window schedule or a proved retained-register ABI
across weight-bank boundaries changes those premises and needs a separate
bandwidth/issue analysis.

Retaining all 23 A panels may fit the 32-entry FP8 register file while keeping
only two live MXU0 accumulators and completing output pairs sequentially.
This requires a compiler-generated loop/order and bank-safe liveness.
Across halted host weight uploads, physical matrix-register preservation
would require an explicit retained-register ABI; current model continuity
does not establish that ABI on U250. Compute-pipeline and accumulator
feedback issue constraints may tighten the load-only ceilings further and
must be included before declaring these schedules attainable.

The compute sequencer audit narrows that uncertainty. In
`SystolicArraySequencer.scala` SHA prefix `a136889c`, lines207-214 permit
the next independent-accumulator compute at the final ReadP0 feed cycle:
the nominal issue floor is 32 cycles. Lines248-255 and287-301 block
same-accumulator reuse until row0 writeback, roughly 64 cycles. Lines259-270
block a weight-slot overwrite through the previous compute drain,
approximately 63 cycles. With two alternating accumulator/weight slots and
a 35-cycle load cadence, same-slot recurrence is at least 70 cycles, so those
specific hazards do not by themselves tighten the LSU-based steady bound.
The in-flight FIFO depth 3 (lines220-246) supports overlapping computations
at T,T+35,T+70 while earlier results drain. Matrix-register bank and shared
port legality still require a compiled schedule and verifier proof.

For the exact optimized receipt, per-producer model compute-only busy is
2463 cycles; aggregate 163712 =64*2463 +6080 for the down image, with 0
prepack compute cycles. The older 2508 count in the companion prose belongs
to an earlier schedule. Busy is a union/span including fill/drain, not an
instruction initiation floor, so neither count can establish the maximum
attainable useful throughput.

## Physical full-gate infrastructure checkpoint

The distinct all-MXU0 full gate has now passed all 32 source-bound programs
on physical U250, queue4055: DBG1=365280, C01=46260, all outputs and protected
VMEM checked after every image. RTL computeBusy duty is 69.47%, VPU 55.09%,
MXU0+VPU overlap 37.70%, and useful MAC utilization 19.71%. Receipt is in the
Chipyard task `docs/atlas-firesim-u250-evidence/u250-physical-full-gate-32/receipt.json`,
commit `33a2a0a0`. This supports the retained-state loader/counter protocol;
it does not substitute for the connected MLP physical test.

## Comparing the model with the FireSim system

The nominal Atlas compute resources have the same denominator in both
backends. We are not targeting different MXU arithmetic peaks. What differs
is the system included in the execution/timing model and measurement window.

| Aspect | Current npu_model experiments | Physical FireSim U250 experiments |
| --- | --- | --- |
| Atlas execution | Software timing and pinned RTL numerical model | FireSim-transformed RTL executing on FPGA |
| Resident cycles | Useful prediction, subject to model agreement | Measured target cycles; several exact cross-backend matches |
| Memory path | Configured direct-AXI model; ideal link 2 B/cycle | Atlas DMA through target SerialTL/AXI/FASED DDR3 path |
| Host orchestration | Python harness in current kernel tests | Rocket target program performs staging, launches and checks |
| Unit events | Model all-op/compute-only definitions | RTL activity bins; definitions must be matched |
| Wall time | Python/runtime cost | FPGA emulation, bridge and host costs; not silicon latency |

Report two scopes on both backends wherever support is qualified:

1. **Resident kernel parity:** identical binary, source data, VMEM layout,
   oracle and target interval. Report per-unit useful throughput, target
   cycles, activity definitions, padding and overlap. Exclude uploads only
   with an explicit resident-kernel label, and report those costs separately.
2. **Streamed system workload:** same source work and declared warm/cold
   boundary, weights/activation traffic and compiler memory plan; include
   required Atlas DMA, target host scheduling and launch gaps. Compare
   component cycles as well as end-to-end latency. Current isolated model
   runs do not qualify Rocket/system timing; model-only components cannot
   be filled with assumed zero time.

Equal resident cycles do not validate memory-system timing. The exact K64
DMA diagnostic takes 6280 direct-AXI model cycles versus 16036 physical U250
target cycles. Conversely, the resident N128 baseline/lookahead and complete
full-gate runs match model target cycles. There is no single conversion
factor between the backends. Calibrate compute, DMA transaction sizes and
latencies, bandwidth and overlap separately with source-equivalent programs.

The conditional 40% vision-contraction roofline at the model's ideal 2 B/cycle
and minimal logical traffic is not a FireSim or silicon bound. The current
optimized model actually achieves 3.08% due to its transfer schedule and
overhead; the corresponding full-size physical DRAM run remains pending.
Exact physical DMA transaction observation awaits the 25-event bitstream.

## Run-status checkpoint: November 11, 2026, 22:56 Pacific

| Workload/test | Physical U250 | npu_model / compiler |
| --- | --- | --- |
| K32 resident control | Exact output/counters passed | Qualified |
| True-chain N128 baseline/lookahead | Both passed: 20116/18948 target cycles | Exact two-seed model states/cycles |
| Full gate, all 32 source groups | Passed: 365280 target cycles; 19.71% MAC | Exact two-seed same-Core proof |
| Tiny K64 Atlas DMA/DDR3 diagnostic | Exact output passed: 16036 cycles; no exact DMA A/D ROI counters yet | 6280 cycles on current direct-AXI model |
| Connected 66-phase MLP 45.61% | Packet/ELFs prepared; guarded prefix queue job 4057 submitted | Fresh two-seed all 66 packet replay passed at 206572 cycles |
| Dedicated MXU1/VPU isolates | Pending | Source-value numeric/model diagnostics qualified |
| Full-size DRAM vision contraction | Pending | Optimized 19167997-cycle two-seed exact contraction; bias/runtime quantizer excluded |
| Full attention/layer and full SmolVLA action chunk | Not qualified | Partial attention diagnostics; full-flow artifact still under compilation/verification |

The separate Sophia Lake silicon board's last retained receipts qualify the
resident N128 pair at 20116/18948 cycles with restore evidence. Its present
connection/power state has not been freshly checked in this status update.
Do not attribute U250 occupancy counters to that silicon board.

The25-event DMA-observer U250 build has reached global placement; no new
bitstream yet. The current 15-event bitstream remains qualified for compute
activity. Full-flow materialization has generated 1773 accelerator-region
directories but has not yet published a complete qualified application.
Its selected plan still contains 65 host layouts and 18 predicates, plus the
application executor's region-buffer boundaries; therefore no complete
Atlas-resident full-model execution is claimed. Hardware kernel receipts
also retain the unresolved post-UART HTIF exit timeout separately from
validated Atlas ROI results.
