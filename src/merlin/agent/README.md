# Agent experiments

Merlin runs an author against an independent grader, snapshots each candidate, and reports its checks and measurements. A study repeats a common task under several tool or feedback grants. A staged run carries a selected compiler from one objective to the next.

## Run an experiment

From the repository root:

```sh
CONFIG=examples/designs/gemmini/experiments/raw-matmul/run.json
merlin agent tools "$CONFIG" --level 1
merlin agent doctor "$CONFIG"
merlin agent run "$CONFIG" --level 1
```

Use `merlin agent study STUDY --plan` to inspect arms and repeats. For a prepared compiler study, add `--prepared-inputs PREP/prep.json` to validate the captures and configuration used to produce the receipt. `merlin agent status RUN_DIR` summarizes a run; `run --resume --run-dir RUN_DIR` continues it. [Agentic-loop notebook](../../../examples/tutorials/03-agentic-loop-experiment.ipynb) · [Gemmini study](../../../examples/designs/gemmini/experiments/)

## Configure the task and grading

The study and run commands read JSON and YAML. A study can embed the run settings
under `run` alongside `arms` and `repeats`. The
[Gemmini scheduling study](../../../examples/experiments/gemmini-scheduling.yaml)
also declares its test shapes and compiler seed generation in the same file.

An inline study can add named overlays under `runs`. Set an arm's `run`
to the overlay name to inherit the base run and apply the same mapping, list
and named-tier or stage merge rules as a sibling configuration. Inside
`runs`, `extends` can name another overlay as its parent. Merlin pins
each selected overlay in the preparation receipt. Use `--variant NAME` to
inspect or run one overlay directly. [Gemmini optimization pilot](../../../examples/designs/gemmini/experiments/compiler/optimization-pilot.yaml)

Paths in the run configuration resolve relative to that file. The `task` declares the prompt, instructions, optional skills, named paths, and broker-supplied inputs. The `experiment` selects the grant level and optional tool additions or removals. Use `merlin agent levels` and `merlin agent tools CONFIG` to inspect the tools available to each arm.

A grader tier declares its command, working directory and timeout. Keep its working directory outside the candidate workspace. The command can read `MERLIN_LOOP_WORKSPACE` and returns a JSON verdict with `passed`, a summary, and per-check results. Measurements may add metrics and artifacts.

- **Gate tiers** determine candidate correctness during the run.
- **Measure tiers** supply metrics used for comparison and objectives.
- **Advisory tiers** return feedback to the eligible grants.
- **Final tiers** run after selection and can use a distinct evaluation seed and held-out inputs.

The runner snapshots a candidate before grading. It distinguishes grader errors, such as timeouts and malformed verdicts, from a compiler that executed and failed a check. Use the `budget` section to bound rounds, time and optional estimated cost.

## Overlap grading and tuning

Consecutive gates with the same `gate_group` collect independent findings even when a peer fails.
Set `grader.parallel_gates` to run those commands concurrently on separate snapshot copies.
Results stay in declaration order. A failed group blocks later groups and scored measurements.
Set `grader.parallel_measures` separately for independent performance families.

A stage with `early_tuning: true` borrows the next team's public development assignments.
It requires the development grant and performance feedback. With background grading,
`development_status()` shows the most expensive passing cases in the pending round.
The brief also includes these provisional estimates. The evaluator checks the snapshot digest
and only publishes complete estimates from a pinned model. Final tiers remain private.

### Check transfer boundaries before scoring

The Gemmini development study runs a separate dense correctness tier with
`grade-panel --kind dense --runtime-evidence --transfer-probes`. For each
mapping the selector reads the operand format and mover from the current
spec and the M, K and N extents from the prepared panel. It samples the
nearest available shape above the load limit along K and N and the longest
available single-row case on each axis. Ties favor less work. A command
field can encode a value that exceeds the hardware transfer limit.

The checker reads committed registers in the measured Annotated Spike
window. It decodes configuration and movement commands with the ISA, then
checks the active format, row byte count and alignment against the software
contract. The verdict records per-direction maxima and both the panel and
current spec digests. This bounded check currently requires a single mover.
Passing it covers those traces only. Small RTL replays remain separate.

### Repair and provisional tuning

The [development study](../../../examples/designs/gemmini/experiments/compiler/development-el3.yaml)
maps each early specialist to required correctness tiers. The first partial grade that
satisfies a complete set of prerequisites requests a handoff. Pending grades settle first. The driver independently grades the release and at most one distinct audited
runner-up. Each eligible specialist gets the same frozen source as the repair worker,
a private workspace, its prerequisite checks and its own measures. Missing checks block admission.

Only a repair passing the full functional stage can advance. Merlin merges each proposal
against the repaired compiler in order. It compares the current and combined trees on the
same assigned measures and on every earlier accepted family. A proposal must improve
its objective without losing checks, losing timings or regressing any protected family.
An individual timed case may regress by at most 1%. The
ordinary performance stage still checks the wider objective. Inspect the generation's
`recovery` entry in `stages.json` and the paired grades in `recovery/comparisons/`.

### Derive the team from the design and public tests

Use the [Gemmini workflow](../../../examples/designs/gemmini/experiments/README.md#derive-a-development-team)
to inspect the design, check the prepared inputs and print a plan. The packaged protocol
supplies the budget, tools, grading commands and release criteria. The author supplies
the accelerator spec. The planner reads the public PyTorch and IR census, checks the
dense operand formats and shapes, and records matching compute-array geometry from
CIRCT. Matching shapes alone say nothing about throughput.

```text
spec + public test bundles + RTL facts
  └─ prepare → workflow.json and pinned prep.json
       ├─ common correctness checks + family checks
       │    ├─ failure → repair owner
       │    └─ verified family → isolated optimization author
       ├─ combine proposals → independently regrade the combined compiler
       └─ run application checks → retain the qualified compiler
```

With `specialists: auto`, each prepared timing family gets a module owner,
a public goal, prerequisite gates and one measured objective. A new family without
custom graders gets a public replay gate and a private score against the qualified
`<family>.json` beside the evaluation panel. Preparation rejects unmatched public and
evaluation rosters. Preserve stricter checks where a target requires them. The
functional coverage table records the selected test expectations separately. A host
attention test cannot establish timed accelerator coverage.

`max_concurrent_authors` limits active writers, including repair. Keep the lead first.
For waiting workers, investigate missing profiles first. At each slot release,
rerank the queue from the accepted compiler's public gates. The score is the mean
gap between observed cycles and the largest rated service demand, multiplied by
the number of related application occurrences (minimum one). The count includes
phase repeats. Geometry matches for readout and connected probes indicate potential
use, not proven applicability. Scores are queue hints and may overlap. They do not
predict additive model savings. Each running author keeps its assignment.

The [fixed](../../../examples/designs/gemmini/experiments/compiler/coordination-fixed.yaml)
and [adaptive](../../../examples/designs/gemmini/experiments/compiler/coordination-adaptive.yaml)
studies compare initial order against reranking. Both derive the same responsibilities,
with three slots, identical gates and a four-hour authoring budget. With more authors
than slots the stage cap is divided by the number of waves, rounded up to whole waves.
Compare the plans, input digests and runner pins before comparing accepted changes.
One pair is a pilot. Use additional seeds to measure variability.

The independent grader
decides whether to keep the change. `early_budget` limits provisional turns.
`integration_lanes` controls concurrent comparisons. Mutable baseline builds use one lane.

Merlin can combine new sibling packages in the generated Python package map when
both edits only register distinct children of existing directories. Conflicting
source edits require reconciliation. Every merged tree still needs grading.

### Inspect a grade

```sh
merlin agent activity "$VERDICT" --out out/activity
```

Inspect `programs.csv` for placement, guest instructions, bytes, MACs and cycles.
`units.csv` gives reservations and occupancy. `overlaps.csv` records simultaneous
activity for pairs observed by the model. `counters.csv` keeps the instruction classes,
target commands and wait counters. Missing timing stays blank.

For a window of C cycles, active fraction is active cycles divided by C. Reservation
utilization divides busy unit-cycles by C times capacity. Across a group, use total
busy unit-cycles over total capacity times C. For simultaneous host and device work
the report bounds overlap using the available active intervals. Adding busy cycles
would double count overlap. Static site counts and canonical integer MACs count each
recognized placement once. They do not count dynamic visits or host scalar work.

The modeled roof uses executed shape MACs W, the inverse MAC service price P and
independent DRAM service rates R and S in bytes per cycle. With read and write bytes
B and D, ideal service takes at least `L = max(W/P, B/R, D/S)` cycles. Roof attainment
is `L/C`. DRAM intensity is `W/(B+D)`. Each other boundary uses its own byte count.
Use `static_integer_macs` to hold canonical source work fixed across schedules.
A zero-MAC test has no MAC roof. These rates reflect the pinned simulation model.
Measured silicon bandwidth and physical lane occupancy need independent instrumentation.

### Inspect compute, traffic and overlap

```sh
python -m merlin.agent activity evaluation/verdict.json --out analysis \
  --calibrate-from development/verdict.json --plot
```

The optional plot needs Matplotlib. Each row of `streams.csv` describes one
boundary and direction. DMA payload, device requests, local traffic and DRAM
beats can cover the same data. Keep their intensities separate. The service
estimate uses padded MACs divided by the compute rate, DMA payload divided by
the smaller of port width and inverse byte price, and DRAM bytes divided by
port service. The largest ratio in cycles defines the ideal service limit.
The useful roof is useful MACs divided by those cycles. A memory-to-compute
ratio above one indicates greater transfer demand. `near_limits` includes
demands within 5% of the largest. Low attainment calls for inspecting issue,
queue and data dependencies before diagnosing saturation. Host activity is
reported separately, especially for mixed precision and host-only phases.
`host_exceeds_service` and `host_exceeds_p95` flag a CPU resource whose
busy unit cycles divided by capacity exceed the largest rated device or
memory demand. This identifies host work worth inspecting. The reservation
can overlap device work and does not measure exclusive host latency.

Calibration takes the nearest-rank 95th percentile of each positive whole-window
rate over at least five distinct development executables. Program name or ELF
overlap and mismatched models are rejected. Use disjoint shapes and equivalent
protocols. Rate estimates depend on the mix of probes and include stalls.
Check `p95_unrated` and `p95_outside_envelope`. A result above 100% means
the measured rate exceeded the calibration set's estimate. Compare several
independent calibration panels before treating a ranking as stable.

An independent RTL or board monitor can supply `--counter-trace trace.jsonl`.
The header requires `schema=merlin.counter_trace.v1`, `source` (rtl or board),
`monitor_sha256`, `elf_sha256`, `scope_sha256`, `cycles`, `pe_count` and
`ports` mapping port names to bytes per cycle. Each zero-based tick records
`cycle`, `pe_mac_mask` (one bit for each MAC that actually fired) and
`accepted_bytes` for all ports including idle ones. The monitor must observe
handshakes at the stated boundary. Trace identity and consistency checks do
not certify the monitor itself. Physical PE or deployed DRAM claims require
appropriate board measurements. Model activity never fills absent board data.

During a turn, `development_checkpoint()` queues public cases across assigned families.
A repeated call on unchanged sources advances to unseen cases within that session.
Use `development_checkpoint(knob="slots", limit=6)` only if the compiler declares that
parameter. The broker tries the selected setting and the other declared values on the
same cases, one parameter at a time. It uses boolean alternatives or numeric endpoints
for domains without explicit choices. Inspect results with `development_result(job=...)`.
A snapshot submitted here never enters selection automatically.

Run `python -m merlin.agent.telemetry RUN_DIR` to inspect CPU samples and subprocess
totals. On Linux with CPython, grade directories contain `phase-usage.jsonl` logs.
Compile counts OOT driver invocations. Link includes native object compilation.
Simulation covers commands launched by the common engine. Elapsed intervals can
overlap. The sums exclude uninstrumented work and do not measure host utilization.

Set `budget.max_rounds: null` with a positive `max_wall_s` for time-limited authoring.
The study deadline covers workers and waiting. The agent cap counts active turn time.
With `stagnation_rounds: 5` the brief requests a new diagnostic after two consecutive
blocked turns or identical trees. Five identical snapshots or five blocked turns without
progress trigger a checkpoint. Pending grades settle before the handoff.

## Build a compiler

A compiler experiment uses an OOT workspace and records versions of the graded changes. For `merlin.placed` input, the shared plan in `global-opt/plan.json` controls transformations and placement. The target driver lowers the placed functions, runs the target passes, and generates executable code. [OOT format and grading](../../../docs/oot-repository-format.md)

The `oot` configuration selects the target, compiler flavor, dialect levels and input boundary. `oot.design_input` names the spec from `task.paths`. `oot.accepts` can supply starting interface dispatch forms. The design generator selects typed tile mappings. See the [compiler run configuration](../../../examples/designs/gemmini/experiments/compiler/run.json) for a complete example.

`compiler_profile` sets how much of Merlin the author can read and call.

| Profile | Scheduling IR and planner | Library passes |
|---|---|---|
| `framework`, `dispatch` | hidden, so a generated `commands` compiler cannot compile | refused |
| `planner` | readable | hidden, and refused by name or as an edited copy |
| `optimized` | readable | readable and callable |

Compare `planner` with `optimized` to measure the library: both compile the same generated seed. [Library study](../../../examples/experiments/gemmini-library.yaml)

## Stages

A staged experiment can establish correctness, optimize an objective, and qualify whole captured phases. Every stage uses its declared tiers and can seed its starting workspace from a selected version. Use the same inputs, engine and toolchain for each pair of performance measurements. The [Gemmini grader](../../../examples/designs/gemmini/experiments/compiler/grader/README.md) shows how offload and numerical checks accompany the performance tiers.

### Background grading

Set `grader.background` for snapshotted grading while the author continues. `grader.lanes` bounds concurrent grading and `grader.ahead` bounds speculative rounds. The shared [CPU pool](../../../docs/cpu-pool.md) coordinates grades, simulator runs and author self-checks.

## Inspect a run

`run.json` records the resolved configuration. Under `rounds/<n>/`, inspect the brief, agent turn, snapshot, and verdict. Compiler experiments also write a version history in `oot.git`. The final verdict and summary identify the selected result. [Output layout](../../../docs/out-layout.md)

The [Codex adapter](codex/README.md) describes turn execution. Tool and role prompts under `prompts/` ship with the experiment runtime.

## Integrating parallel compiler changes

The default development team uses `specialists: auto`. Controlled ablations can freeze named assignments.
Each role names a goal, measured tiers and optional required mappings, readouts,
formats or reductions from the design. The first role coordinates shared interfaces.
Use one module per responsibility. Ownership is guidance and the merge still
checks all edits. A new engine needs a real measured tier before a specialist
can optimize it. See the [Gemmini study](../../../examples/designs/gemmini/experiments/compiler/development-el3.yaml).

```text
accepted tree + worker diff ──> isolated candidate ──> correctness and timing
             + another diff ──> isolated candidate ──> correctness and timing
                                                        |
                       decide in submission order <─────┘
                         |                  |
                    same base          changed base
                    check floors       merge again and regrade
```

`integration_lanes` bounds speculative grades under one CPU pool. A mutable
baseline build forces serial grading. Disjoint edits merge automatically.
The notes file permits a union merge. Package registration follows the checked rule above. Overlapping compiler edits go back
to the lead. With `reconcile_rounds`, a final author can reconcile the best
remaining conflicts against the current incumbent if authoring time remains.
The resulting tree passes the same independent grading and regression checks.
The resulting commit is the unit of promotion. Never combine scores across trees.

`reuse_executions` shares development simulation receipts within a run. It
requires a pinned, single-job Annotated Spike engine. Matching evidence includes
the executable, inputs, case, measurement scope, engine settings, model and
timeout. A duplicate waits outside the CPU pool. A timeout suppresses identical
retries for one hour and supplies no cycles. A changed binary is eligible
immediately. Fresh, final, paired, witness and dedicated command checks run
independently. Compilation and admission still run on every candidate.

Set `cpu_budget` to the required CPU pool size and process affinity width.
Set `sample_seconds` for a live `utilization.jsonl` stream. Inspect the arm
directory during or after a staged study with the following command.

```bash
python -m merlin.agent.telemetry "$ARM_DIR"
```

CPU fraction divides sampled process-tree CPU seconds by elapsed seconds times
the CPU allowance, including time spent waiting for the author. Slot reservations
and queued requests are instantaneous samples. Short jobs can fall between them.
The worker list includes pending and locally graded versions. The promotion list
uses only independently accepted integrations from `stages.json`. Each entry
reports its own scores, including unavailable measurements. After a restart the
summary weights each process by its own sampled CPU allowance and duration.

### Compare coordination strategies on one compiler

The [solo](../../../examples/designs/gemmini/experiments/compiler/coordination-solo.yaml),
[delegated](../../../examples/designs/gemmini/experiments/compiler/coordination-delegated.yaml)
and [specialist](../../../examples/designs/gemmini/experiments/compiler/coordination-specialists.yaml)
pilots continue the same compiler commit. Solo has one writer. The delegated
writer can choose up to two helpers. The two specialist writers own separate
dense and readout objectives. Each pilot independently checks the seed before
starting the 180-second authoring clock. A failed check or missing measurement
stops admission. Up to 300 seconds remain for grading submitted changes.

Use one CPU allocation of 15 logical CPUs and run the pilots sequentially.
Set `SEED_RUN` to a compiler run containing `oot.git`, `COMMIT` to the full
compiler revision, and `INPUTS` to the same array of `--input NAME=PATH`
arguments used for the development study. Choose a fresh `OUT` directory.

```bash
configs=examples/designs/gemmini/experiments/compiler
for mode in solo delegated specialists; do
    study="$configs/coordination-$mode.yaml"
    dir="$OUT/$mode"
    python -m merlin.agent prepare "$study" --out "$dir" "${INPUTS[@]}" || break
    python -m merlin.agent study "$study" --out "$dir" --prepared-inputs "$dir/prep.json" \
        --only EL3-cca --repeat 0 --continue-from "$SEED_RUN" "$COMMIT" || break
done
python -m merlin.agent.telemetry "$OUT"/{solo,delegated,specialists}/EL3-cca/rep-0
```

Read `speedup_over_seed` as seed cycles divided by final compiler cycles on
the same input. A retained seed scores 1. The comparator checks the author
model and effort, inputs, gate names, clocks, CPU budget, seed timings,
engine fingerprints and baseline identities. It also compares source manifests
when supplied. It reports time to first accepted integration including grading.
Inspect `helper_threads` and tool calls to see whether delegation happened.
Token totals are lower bounds when a turn lacks usage. The aggregate token
allowance is checked between turns. A single pilot tests the harness and
cannot establish which strategy generalizes.
