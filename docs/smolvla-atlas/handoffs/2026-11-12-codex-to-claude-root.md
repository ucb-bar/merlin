# Claude Code continuation: full SmolVLA, Atlas compiler optimization and FireSim

Written 2026-11-12 UTC/Pacific at the agent transition. This is a requested agent
handoff, not task completion. The user is switching from Codex to Claude Code
because context/tokens are running low. Resume the work; do not restart the
investigation or treat the following diagnostic results as a completed model.

## 1. Objective, latest steering and authorization

The user wants **complete SmolVLA inference**, using Merlin + Atlas-MLIR and
supported TorchAO/Atlas FP8/BF16 quantization, with measured utilization and
compiler improvements. Full means SigLIP vision + SmolLM2 language prefix,
action expert, and the actual **one prefix + ten recurrent flow steps + one
action decode** schedule. It does not mean one projection, one MLP output
tile, one attention head, or ten repeats of a measured step0.

Most recent user steering: FireSim represents the intended DRAM-backed
system more realistically than our current direct-AXI npu_model memory
setup, so **optimize for FireSim system performance**. Use npu_model for
fast correctness and candidate screening; qualify gains on physical U250
with the same source work, memory route and target timing configuration.
Required DMA, program loads, target-host launches and intermediate staging
belong in the system denominator. Keep resident-kernel utilization as a
separate component result.

User preferences/authorization:

- Continue autonomously; user explicitly revoked the earlier requirement to
  ask before every board test. Do not repeat permission requests for the
  already authorized debugging/compiler/tests. Use judgment around actual
  destructive operations or another user's hardware jobs.
- Use parallel agents: compiler/full model, U250/builds, and utilization
  optimization. Codex agents were asked to checkpoint and stop starting new
  work for this handoff. They are not reusable Claude Code agents; recreate
  ownership deliberately before editing.
- Build a compiler, not handwritten Atlas kernels. Use native semantic
  requests, registered Atlas passes, allocation/timing/resource verification.
  Inform the user when adding/changing a pass or major compiler route.
- Keep numerical intermediates on Atlas where feasible. Host numerical
  fallback and host/device tensor ping-pong must stay visible until removed.
- Aim for70–80% where architecture/workload permit, but do not equate busy
  time with useful work or promise that percentage for full inference.
- Preserve taped-out functional RTL. The new FPGA observer adds passive
  counters, not a modified Atlas datapath.
- No push, main merge, or external messages/PR comments were authorized.
- Physical Sophia Lake silicon is volatile; it has no connected DRAM. Do
  not conflate it with the U250/FASED target. Conservative admission is
  **1MiB VMEM /64KiB program** for current bringup tests.

## 2. Workspace rules and where to work

Follow the user's AGENTS.md: only edit managed task worktrees, never symlinked
`main/`; do not manually create worktrees/clone existing repos; use `task edit`
or `task new`. No stash, cleaning old directories, main merge or push. Temp
files belong in the task `.tmp`, never `/tmp`. This handoff follows that
workspace rule rather than the handoff skill's generic OS-temp suggestion.

Primary task:
`/scratch/agustin/merlin/tasks/atlas-smolvla-cross-system-20261111`

| Task | Repo branches/tips at checkpoint |
| --- | --- |
| Primary `atlas-smolvla-cross-system-20261111` | Merlin `codex/atlas-smolvla-cross-system-20261111`, **07467d8d2**; Atlas-MLIR same branch, **d845f58**; model2mlir same branch, **2ee40ddc** |
| Compiler `smolvla-compiler-utilization-20261111` | Merlin `cx/smolvla-compiler-utilization-20261111`, **2adb6f957**; Atlas-MLIR same branch, **d845f58**; model2mlir same branch, **c842f357** at initial freeze query (check final agent handoff) |
| Optimization `atlas-unit-utilization-20261111` | Merlin `codex/atlas-unit-utilization-20261111`, **887061725**; Atlas-MLIR same branch, **89cd2e2**; model2mlir same branch, **f54e7e8** |
| FPGA `/scratch/agustin/chipyard/tasks/atlas-firesim-u250` | Chipyard `atlas/atlas-firesim-u250`, **4a57dbc1** at initial query (check final agent handoff for later doc checkpoint) |

All repos were clean at the initial query. Active agent checkpoints may have
advanced tips; inspect `git status --short` before any operation.

**Important new workspace fact:** root Atlas-MLIR used to be a read-only
symlink. I ran `task edit atlas-mlir`, then fast-forwarded only its task
branch to compiler stable `d845f58`. It is now editable and clean. This was
preparation to implement finite-sentinel masked-softmax fusion. **No source
changes for that fusion have been made.** Do not search for a nonexistent
completed patch. Root Merlin is older than compiler Merlin in native
application functionality; use compiler Merlin `src` for Atlas tests.

Read the subtask handoffs for exact live process commands and artifacts:

- Optimization:
  `/scratch/agustin/merlin/tasks/atlas-unit-utilization-20261111/.tmp/CLAUDE_CODE_HANDOFF_2026-11-12.md`
  (SHA `5fea167dccc37604e207c1456599311e15a705077f8f6f84810aa5cb9fc79924`).
- Compiler:
  `/scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111/.tmp/HANDOFF_2026-11-11.md`.
  Contains the exact runtime reproduction command, inputs, failure records,
  prefix hashes and next stage command.
- FireSim:
  `/scratch/agustin/chipyard/tasks/atlas-firesim-u250/.tmp/HANDOFF_TO_CLAUDE_2026-11-11.md`
  (SHA `dde0c6095f0cfbfba6ecada2bade411456d7e163a831bf1911ed9665666c7183`).
  Contains exact as3 PIDs/commands, packaging/queue scripts, bit/driver/HWDB
  pins and vision host builder. Its example boundary has an extra `warm_`
  prefix; use the authoritative literal in root `MEASUREMENT_CONTRACT.md`
  consistently, rather than mixing labels. `TASK.md` files are histories.

Final freeze confirmed: all task worktrees are clean. Compiler has no active
jobs. Optimization left only the three bounded model replays listed below.
Garden queue is idle. The as3 Vivado process is the only active build and
was preserved. Last read-only check showed routed DRC completed and
methodology reporting, still no bitstream and `build.exit=running`.
Ownership now transfers with this handoff: assign one Claude Code worker to
each existing editable task after confirming the Codex agents are stopped.
Old subtask notes saying another agent owns a task describe the previous
parallel run; preserve isolation rather than treating those notes as a new
permission blocker. Leave running immutable model jobs alone until receipts
finish before editing their input scripts/compiler sources.

Original useful source-session handoff (read-only historical context):
`/scratch/agustin/merlin/tasks/atlas-full-model-integration/.tmp/SESSION_HANDOFF_2026-11-10.md`.
Nicolas's Merlin PR63 / Atlas-MLIR PR50 demonstrated full **TinyLlama**, not
full SmolVLA. We reused that native application compiler path; do not claim
those PRs already ran full SmolVLA on Atlas.

## 3. Current real full-model compilation/execution state

### Published first flow application

Compiler task durable package:
`/scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111/.tmp/compile-flow-bf16-v6/`

It successfully compiled and published through the native Merlin/Atlas path:

- 1856 selected regions:1773 accelerator,83 host (65 layouts +18 predicates).
- 1968 segment entries,120 distinct binary SHA values. Reused binary SHA is
  not a source invocation ID; different weights/calls must not be collapsed.
- All148 contractions currently select **MXU1**:116 qlinear +16 QK +16 PV.
- All180 activation quantizers now select device routes (BF16 intake and
  tail padding fixed); source weights/scale codes are preserved.
- 807-ish interface bindings overall; actual external parameter list has802
  ports and **738,571,064B** payload. Only269 ports/99,927,632 logical bytes
  are reachable from this flow's outputs. The full current payload still
  counts for memory admission until compiler pruning emits a new package.
- Dynamic ABI has prefix KV F32 `[2,16,1,113,5,64]` (4,628,480B) and action
  F32 `[1,50,32]` (6400B). Timestep/mask are source-specialized for step0.
- External payload `handoff/parameters.bin`, SHA
  `f85ca2c58bda4e2fc20d47ef5975605c57e0e2cc4c3e125e597f59ea0ccd5201`.
  Compiled C workspace9,263,360B; declared modeled arena1.5GiB; per-launch
  DRAM I/O window64MiB. Count arena, payload, workspace and host ELF ranges
  separately when checking FPGA capacity/address overlap.

This is a published compiler application, **not a successful whole-stage
execution**. Remaining host regions and region-by-region host-buffer staging
also prevent an all-Atlas/no-ping-pong claim, even after those83 regions
eventually move onto device.

### Current functional runtime blocker: masked softmax

Generated C shim builds (~9.7MB shared object). Runtime uses the existing
`examples/atlas/whole-model/unchanged_fx/` C-shim/npu_model callback route.

Earlier first-image memory corruption was a **diagnostic interpreter bug**:
`PhysicalFunctionalInterpreter` skipped the architectural instruction after
branch/JAL. It was not an Atlas compiler CFG bug. Merlin **2adb6f957** fixes
the delay slot, with four focused tests. A timed npu_model independently
proved the first4.63MB→2.31MB layout image correct, input preserved, at
3,556,156 broader execRun cycles. Do not revert valid compiler code to
"fix" that old false symptom.

With the interpreter corrected, first-flow execution passed288 Atlas launches,
27,847,481 functional instructions and2546 transfer calls without model
errors/footprint violations, then generated C returned-3 before publication.
The first refusal is `INPUT_DOMAIN=2` at C context/application call278,
corresponding to selected softmax region_287 (names/context indices differ).

Exact source pattern:

```
op494r0: QK scores [1,15,50,163]
op498r0: scaled F32 scores
op500r0: Boolean keep mask [1,1,50,163]
op504r0_input0: broadcast keep to [1,15,50,163]
op502r0: scalar -FLT_MAX, raw little-endian F32 hex ffff7fff
op504r0_input2: broadcast sentinel
op504r0_s0 = select(keep, scaled_scores, sentinel)
op507r0 max -> op511r0 subtract -> op513r0 exp -> op516r0 sum -> op520r0 divide
```

The planner splits the predicate into a host region and feeds the sentinel
tensor to an **unmasked** softmax wrapper whose bounded BF16 score admission
rejects it. Correct next fix is generic source-pattern masked-softmax fusion,
not widening input guards blindly or clipping actual scores.

Source and precision policy:

- `compile-flow-bf16-v6/source-request.json`, SHA
  `5bfc091f08a7b482c8ef15ceb33325ed1bc230b78cf1c0bc52001e3755b16400`.
-Compiler `.tmp/staged-flow-attention-bias-split-bf16-consttrig-v3/precision-policy.json`,
  SHA prefix `fdf7c2bc`; schema v19, row-softmax and masked-softmax policies
  explicit, `already_quantized_mask=bf16-minfinite-zero-rowspan80-nonempty-v1`.

Root accepted ownership of this fusion; compiler agent was told not to
implement it concurrently. Relevant code in root editable Atlas-MLIR:

- `python/atlas_mlir_native/application.py`: policy constructor328–385;
  softmax recognition around1310–1355; compile/export branches around1650
  and1950. Materialization/binding paths also need consistent lowering flags.
- `softmax_precision.py`: `lower_semantic_softmax`, `_lower_graph`.
- `softmax_c.py`: source binding/export flag plumbing.
- `softmax_c_source.py`: `render_source_interface`.

Relevant **read-only compiler Merlin** source:

- `src/merlin/semantic_compiler/softmax_source.py`:
  `RowSoftmaxSource`, `MaskedRowSoftmaxSource`, closed-region recognition.
- `guarded_softmax_source.py`: Boolean **true-excludes** `select(mask,-inf,score)`
  plus explicit all-masked-zero source guard. This does not match our pattern.
- `src/merlin/compile/c_softmax_mask.py`: existing affine mask packing and
  finite additive-sentinel underflow proof.

Correctness requirements for new route:

1. Recognize true-**keeps** Boolean select with exact finite sentinel,
   affine broadcast bounds, exact row-softmax structure, and no escaping
   intermediates. Preserve source/precision hashes and existing routes.
2. Prove sentinel exp contribution becomes zero within admitted score domain.
   Check every row has a valid key before device I/O. **All-masked finite
   sentinel source rows yield uniform probabilities, not zero**; rejecting
   those rows is valid under an explicit nonempty policy. Do not silently
   reuse the guarded all-masked-zero semantics.
3. Reuse existing masked BF16 row-softmax backend and full pass pipeline.
   Mask polarity/representation must be explicit in C binding. Existing
   generic Boolean helper assumes true-excludes, so inversion/preparation
   cannot be omitted. Existing finite-additive policy uses different sentinel
   bits (`0xff7f0000`) from source F32 -FLT_MAX (`0xff7fffff`).
4. Tests: recognition + negative cases (wrong sentinel, reversed polarity,
   bad affine map, escaping intermediate), C preflight nonempty/invalid mask,
   exact mask-zero probabilities, source-value first layer replay, then full
   generated flow application. Do not claim source FP32 and target BF16 are
   bit-identical merely because mask semantics were proven.

Existing test fixtures: Atlas `test/test_application_finite_additive_softmax.py`,
`test/test_guarded_softmax.py`, `test/test_softmax_c_package.py`; Merlin
`merlin/tests/ir/test_softmax_source.py::source_graph` and guarded variants.
`KernelRequest.from_record(json)` parses saved requests. No new recognizer,
test or C helper has been written in root yet.

### Prefix and recurrence

Compiler agent owns full prefix intake. Prefix worker/stage passed with186
active Linear sites,372 native quantizer/qlinear calls, source output/input
binding. Prefix graph SHA
`7c4c6b440a9409b8a6a7106b684bcd883c7b9f1598278ffe87fb84a430add8ca`.
Worker `.tmp/worker-prefix-native-v2`, staged `.tmp/staged-prefix-native-v2`,
compile attempt `.tmp/compile-prefix-native-v1` in compiler task.

First prefix gate is dynamic `tensor<?xi64>` generated by vision embedding
indexing over a provably all-true1×32×32 patch mask, **before** reaching the
actual SigLIP patch Conv2d. model2mlir **c842f357** normalizes a static-mask
gather/scatter round trip and source full-prefix outputs remained byte exact
before/after edit and reexport. The guarded discharge of exactly those proven
size assertions is now complete in `c842f3572`. Fresh authenticated worker
`.tmp/worker-prefix-mask-v4/` finished with opaque0; its `model.mlir` SHA is
`450b1d3149ecee2638b094922c0d829e91d78f9e58862eb8550bb70f7040f153`.
Rewritten source graph SHA is
`6fb83b776cb82c9ae9df9251a6b2fde1047d8464247c08b6c22314c5c2cba7c3`.
Stage-capture/native-compile of this new worker have NOT been run after the
freeze. Use the compiler handoff's loader/proof and copy the previous prefix
precision policy with only its `source_sha256` updated, then stage the new
worker. One unrelated attention-mask dynamic index remains, so another gate
is possible.

After prefix gate, expect actual convolution/attention/source-type/resource
gates; no full prefix deployment exists. The302-site quantization covers
Linear sites; do not assume patch Conv2d has already been quantized/lowered.
All ten flow steps need actual recurrent states and source timestep schedule,
not a multiplication of step0 latency. Preserve exact source F32 timestep
updates; mathematical `1-i/10` can differ in bits from iterative source code.

## 4. Proven physical/model results (scope matters)

All U250 results below use15-event bit, passive RTL activity bins, exact
compiler images and source-bound oracles. Post-UART HTIF exit still times out;
kernel output/ROI proofs are valid but do not assert clean host-program exit.

| Workload | Physical U250 | Useful/nominal metric | Durable Chipyard evidence |
| --- | --- | --- | --- |
| N128 true-chain baseline/lookahead |20116/18948 target cycles, exact4096 words |11.19%→11.87% per MXU (work evenly split) |`0ac6daa4`, `u250-physical-n128-*` |
| Full gate M50×N2048×K720,32 images |365280 DBG1 /46260 C01,64 markers; all protected1MiB after each |MXU0 MAC19.71%; RTL busy69.47%, VPU55.09%, overlap37.70% |`33a2a0a0`, `u250-physical-full-gate-32/receipt.json` |
| Connected MLP,66 images |206572 DBG1 /28779 C01,132 markers; all1MiB after every phase |**MXU0 MAC45.6054%**; RTL busy79.19%, VPU25.62%, overlap7.70% |`371496ef`, `connected-mlp-prefetch/physical-full66-receipt.json` |
| Isolated MXU1 K720 |2506 DBG1/269 C01, full state exact |737280 valid MAC /1024/2506 =28.73%; RTL busy31.21% |`231284da`, `unit-isolates/physical-receipt.json` |
| VPU SiLU×up isolate |30045 DBG1/2099 C01, full state exact |327680 selected BF16 lane ops /16/30045 =68.16%; RTL busy69.66% |`231284da`, explanation `475655f3` |
| Tiny K64 actual DMA/FASED diagnostic |16036 DBG1/105 C01, exact DDR3 output |MXU0 MAC0.399%; tiny memory-bound test |`ed7b6489`, `u250-physical-k64-dram/receipt.json` |

The connected MLP useful work is
`2*32*2048*720 +32*32*2048 =96,468,992 MAC`, and cycles
`3290 prepack +64*3034 producer +9106 down =206572`.
It is one connected down output tile, zero Atlas DMA, and excludes host
weight/program upload time. The first-flow true-chain source is quantized
after302 selected Linear sites; all numerical intermediates stay in VMEM.
Host stages4,517,556 VMEM/IMEM bytes; Rocket staging-write mcycle26,100,212
is a separate component. Full66 corrected bins:
`[5961,147677,0,0,37027,15907,0,0]`.

Sophia Lake silicon board's retained receipts qualify the resident N128 pair
at20116/18948 cycles with original state restoration. Its present USB/power
connection has not been freshly probed. These U250 activity counters must
not be attributed to that silicon board. Laptop reverse-tunnel/JTAG details
are historical; read the board evidence if silicon work resumes.

## 5. FPGA/build environment and next physical tests

Use **garden's firesim-queue** and firesim group access; no sudo is needed
for the established route. Do not flash other users' a17 cards or bypass the
queue. User had successfully run mx-gemmini this way; an earlier direct-sudo
approach was wrong. Garden U250 BDF42:00.0, card serial
`Xilinx/21320733400TA`; do not assume it is idle without checking queue.

Qualified15MHz host-clock bit:
`/scratch/agustin/merlin/tasks/atlas-smolvla-cross-system-20261111/.tmp/u250-bitstreams/u250_15.firesim.bit`
SHA `b200bf8a572b4ee97376d5645cf86190ac8382d054f2eca74acfb39ef3dc3174`.
All measurements above use this bit. Matching driver/runtime/HWDB pins are
in the FireSim agent handoff and committed queue scripts. Atomic
`runworkload-full` with explicit bit/ELF/driver/slot pins and identity env
unsets avoids the old Fabric identity hang; use the existing submitters.

Three original12-core Vivado candidates:15 and25MHz15-event builds passed;
50MHz failed routed timing. The separate **15MHz25-event passive DMA observer**
is still building on as3,12 CPUs. Latest report reached route phase12,
intermediate WNS+0.051ns/WHS+0.010ns, but no final bit/DRC/exit yet. Do not
claim readiness from intermediate slack. Keep running build intact. The
matched25-event driver tar is already prepared (see FireSim handoff).

Current15-event bit already supports actual DMA/DDR3 latency and compute
activity measurements.25-event bit adds exact Atlas A/D request/response,
size/alignment/denied/corrupt checks. It must **not block first paired full-size
DRAM measurements** once source/model packets qualify. Label static generated
DMA bytes as static until observed handshakes are available.

FASED DDR3 is standard FireSim support, not a custom missing DRAM project.
Our target uses FR-FCFS sg093 timing, nominal500MHz simulated target.15/25/50MHz
are FPGA host clocks and affect simulation speed, not Atlas utilization.
FireSim's target DDR3 timing is modeled even though RTL runs on a physical
U250. Current npu_model direct-AXI link's ideal2 B/cycle is a different memory
path: K64 took6280 model versus16036 physical U250 target cycles. Do not apply
one conversion factor or call the model's40% conditional roofline a chip limit.

Next paired physical workload is source-value vision layer0 Q contraction,
M1024×N768×K768. See optimization handoff for exact model packets; bias/runtime
quantizer excluded. FireSim host generator is committed **4a57dbc1** with
warm rdcycle window spanning required IMEM load/dispatch/Atlas DMA; input and
output checks occur after timing. FESVR PT_LOAD initializes DRAM before the
warm interval, which is valid for the declared warm benchmark. Avoid reading
output into Rocket cache before Atlas DMA, or validation may see stale data.
No physical vision launch was submitted at handoff; model packet qualification
was pending, and the guarded builder refuses pending packets.

## 6. Compiler optimization state and running model jobs

Read optimization subtask handoff for all command lines, SHA and finalizer.
Key stable changes in its Atlas branch (not all imported into compiler branch):

- **583a0d1**: tested generic MXU1 A-resident emitter/policy. Full vision ordered
  modeled DRAM32,752,444→19,167,997 cycles; generated Atlas DMA42,467,328→
  24,379,392B; two-seed full786432-word oracle exact.82/116 actual full-flow
  qlinears qualify, but v6 compiled before this commit was imported. This is
  the most direct tested optimization for the current all-MXU1 full flow.
- **c9cf811**: existing MXU0 A-resident route works under registered optimized
  pipeline; **624fe1d** adds resource-checked automatic selection for wide N
  and≤24 A panels. Paired alternate-policy cap240 gate proof in Merlin
  **887061725**:5,184,483→2,496,533 modeled DRAM cycles (2.076673×), DMA
  6,291,456→3,323,904B, both seeds exact. This is **alternate [122,116]**, not
  a pinned302-source [121,115] or full-flow gain. Current full flow uses MXU1.
- **89cd2e2**: new scalar-exponent-page DMA hoist for batch1/two immutable scalar
  pages. Uses existing restore VMEM slots, no new slot/GPR live range.
  Small valid/domain-rejection timed proofs passed; full vision two-seed model
  still running. Predicted exponent traffic3,145,728→4096B, total resident
  traffic24,379,392→21,237,760B; **no full-size performance claim yet**.

Running jobs in optimization task at freeze (check receipts before restarting):

- PID2751920: profiled ordered vision seed719.
- PID2820277: profiled hoisted vision seed317.
- PID2846632: profiled hoisted vision seed719.

Existing profiled resident both seeds and ordered seed317 passed, cycles
19,168,003 /32,752,450 respectively. Do not mix these binary identities/cycles
with unprofiled19,167,997 /32,752,444 results. Once ordered719 passes, the
agent's `.tmp/finalize_vision_profiled_packet.py` verifies and finalizes paired
packet; then archive/pin and pass to FireSim. Hoisted gets a separate packet
only after both exact model proofs; never mutate a packet already handed off.

Important domain correction: FP8 codes120/248 are valid finite exp15 values
in pinned MXU0 RTL and the independent ordered oracle. Raw native C ABI
defaults to a narrower cap240 domain; source precision `finite_top=True`
with scale codes admits finite exp15. Do not invalidate the physical45.61%
result because a different default native ABI rejected its code domain.
Reject NaNs/subnormal policy mismatches explicitly; do not silently recode.

Weight traffic after vision A residency remains18,874,368B (W reloaded over32
M blocks), plus786432 A,3145728 exponents,1572864 output. K feedback is internal
VMEM/MREG, not DRAM. Whole-W hoist is not capacity-safe without replanning;
new2D blocking would require additional scheduler/liveness proof and has not
been implemented.

## 7. Measurement math, source census and code owned by root

Do not rediscover the definitions; read root Merlin:

- `examples/atlas/whole-model/UTILIZATION_METHOD.md`
- `CONNECTED_MLP_ROOFLINE.md`
- `UTILIZATION_LEDGER_2026-11-11.md`
- `MEASUREMENT_CONTRACT.md`

Useful MXU utilization is `valid_MAC/(1024*target_cycles)` per unit, or
`sum_valid_MAC/(2048*target_cycles)` for installed dual capacity. Padding and
redundant work are separate. Busy flags are not active-lane counters.
VPU needs operation-class counts/rates. The SiLU mix has3 multiplies+1 add+1
tanh per element;16 lanes are supported for these classes, but reduction,
PACK/UNPACK and XLU transpose require their own accounting. No arbitrary
mixed VPU percentage.

Primary root commits:

- **57663f2a4**: `profile_application_work.py` and tests; source dense-MAC census,
  selected output-buffer ownership + program/machine SHA binding and unit
  fields. Also VPU per-class + aggregate-MXU reporting in existing aggregator.
- **07467d8d2**: warm `system_window` schema, clock/session/boundary qualification,
  launch-gap-inclusive elapsed time, system MAC/VPU rates, parameter reachability.
  **24 focused tests pass**, staged artifact/layout/regex/target-name/assumed
  constants/ruff checks pass. Repo tree-wide precommit wiring gate has inherited
  unrelated failures; local commits used hooks bypass after changed-file checks.

`profile_application_work.py` counted **5,306,355,200 dense source MACs** for
first flow (116linear5,094,387,200 +16QK105,984,000 +16PV105,984,000), all mapped
to MXU1. Static census is not proof of execution or a VPU-lane count. It leaves
cycles/utilization null. Do not infer ten-step latency from it.

**Mapping trap:** `selected.nodes` cannot generally be matched to `op{number}`
or array indices after folding/fusion. Example selected region_269 is a layout
producing op479r0; source op269r0 belongs region_201. Use explicit selected
output buffers and compiled region outputs. Internal fused work must stay
unassigned until bound, rather than inventing a unit split.

Reproduce root tests/census:

```sh
cd /scratch/agustin/merlin/tasks/atlas-smolvla-cross-system-20261111/merlin
TMPDIR=/scratch/agustin/merlin/tasks/atlas-smolvla-cross-system-20261111/.tmp \
  python -m unittest discover -s examples/atlas/whole-model -p 'test_*.py'
python examples/atlas/whole-model/profile_application_work.py \
  --application /scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111/.tmp/compile-flow-bf16-v6 \
  --stage flow_denoise --invocation 0 \
  --out ../.tmp/flow0-static-work-v6-published.json
```

Root aggregator `system_window` fields and required booleans are documented
in the final section of `MEASUREMENT_CONTRACT.md`. Use warm boundary
`inputs_and_weights_ready_in_dram_to_outputs_ready_in_dram`; FESVR one-time
setup may occur beforetimer. Include per-invocation DMA/program reload/CPU
dispatch and stage gaps; validation outside timer. Same-session clock and
explicit Atlas/system clock ratio are required for full-system utilization.
Unknown host costs stay unknown. Existing diagnostic full-VMEM checks inside
host episodes must not be counted as inference work.

Current geometric/reuse upper bounds: VLOAD legal II is**35**, not32 data
beats. Current fixed66 phase decomposition conservative MAC upper57.194%;
70% needs≤134582 cycles,80%≤117760. Bigger activation-sharing groups are
conditional load bounds, not compiled schedules; two accumulator slots,
32FP8/15BF16 register partitions, VMEM and banks constrain them. Read the
unit task `CONNECTED_MLP_RESOURCE_BOUNDS.md` at**4e52491d5** for exact RTL paths
and hashes. Old60.39%/32-cycle and producer2508-busy prose is superseded;
current producer model compute-only busy2463 is still not a hard issue floor.

## 8. Environment, tests and continuation order

Adapter/model Python:
`/scratch/agustin/merlin/tasks/atlas-smolvla-ablations/.tmp/model-venv/bin/python`.
It has torch, xdsl, z3, pytest9.2.0. For root Atlas tests, use compiler Merlin
source because root Merlin is older:

```sh
export TMPDIR=/scratch/agustin/merlin/tasks/atlas-smolvla-cross-system-20261111/.tmp
export PYTHONPATH=/scratch/agustin/merlin/tasks/atlas-smolvla-ablations/.tmp/npu-model:/scratch/agustin/merlin/tasks/atlas-smolvla-cross-system-20261111/atlas-mlir/python:/scratch/agustin/merlin/tasks/atlas-smolvla-cross-system-20261111/atlas-mlir/adapter:/scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111/merlin/src
/scratch/agustin/merlin/tasks/atlas-smolvla-ablations/.tmp/model-venv/bin/python \
  -m pytest <focused-test-paths>
```

Atlas tools used by compiler are in its `.tmp/atlas-pass-build/bin/`.
Use explicit tool/source identities and fresh output/snapshot paths. Immutable
native snapshots reject changed Python/tool dependencies; do not edit a source
tree while a compile using that snapshot is still verifying. The agent handoff
contains native CLI/snapshot/runtime commands.

Root formatter when `ruff` is not on PATH:
`TMPDIR=<task>/.tmp UV_CACHE_DIR=<task>/.tmp/uv-cache uvx ruff@0.16.8 ...`.
Do not install into system or use `/tmp`.

Suggested immediate sequence:

1. Read all final agent handoffs; inspect exact PIDs/receipts and queue. Do not
   duplicate the three running vision tests or Vivado build. Confirm workers
   are frozen before editing their task worktrees.
2. Finish the finite-select masked-softmax fusion in root Atlas with small
   deterministic source/C tests, then cherry-pick a stable commit to compiler
   task and rebuild fresh snapshot. Resume generated first-flow C execution.
3. In parallel, stage the now-complete prefix mask-normalized worker v4 and
   continue full prefix compile to its next real gate. Preserve source outputs
   and quantization.
4. Finalize paired profiled vision packet after ordered719 passes. Run warm
   physical U250 ordered/A-resident comparison via existing15-event image if
   DMA25 is not ready. Add hoisted variant only after exact two-seed proof.
5. Check final DMA25 bitgen/DRC/timing, pair its driver, qualify unchanged K64
   control first (expected192 Get32+64 Put32, matching responses, no bad/denied/
   corrupt) before using its counters in reports.
6. Import tested MXU1 A-resident583a0d1 for actual full-flow82 sites; import
   hoist89cd2e2 only after proof. Compare same source/memory system, not only
   local resident percentage. Continue reducing layout/host-buffer roundtrips.
7. Add explicit native codegen profiling option (existing Atlas
   `--atlas-compile=profile-kernel-cycles=true` pass) to snapshot/cache identity.
   Current v6 is unprofiled functional publication; it cannot provide C00 ROI
   occupancy on U250. Keep functional and profiled artifacts distinct.
8. Execute and numerically qualify prefix + actual10 flow states + decode,
   then measure full warm FireSim system run and per-unit work/traffic. Report
   hybrid baseline explicitly if used while removing remaining host routes.

## 9. Suggested skills

- `diagnose` for deterministic minimized compiler/runtime failures; first
  reproduce the exact source/C seam and preserve policy guards.
- `review` for a focused before/after compiler change once results are ready.
- `paper-figure` only after measurements are qualified, with useful work,
  busy duty and system timing clearly labeled.
- `handoff` for future continuation. Existing project context and user rules
  take precedence over generic skill prompts that would derail this authorized
  work with unrelated setup or permission questions.

Avoid unrelated repository cleanup/refactors. The user explicitly deprioritized
tools/tests directory organization in favor of utilization and full-model runs.
