# Common compute abstraction

[Tutorial 07](../examples/tutorials/07-cca.ipynb) builds an OOT compiler, lifts two emitted routines, checks a counted command plan and queries a pinned reference. Expert inputs can be linked or relocatable RISC-V code, assembled words or a raw Atlas image. No expert source frontend is required.

## The design boundary

The six views in `spec/` declare the design. CCA interprets those declarations in shared code.
The host interpreter follows a supported instruction stream. The design describes how
to interpret a device instruction, including instructions that launch a controller.
The field names and configuration paths below refer to files in this repository.

| Source | What the compiler and CCA need |
| --- | --- |
| `isa.py` and the encoding declarations | Match bits, fields, forms, operands, configuration selectors, register definitions and uses |
| `sw.py` and configuration | Mapping stages, tensor indices, tile shape, address units, memory capacities, explicit bank functions, engine resources |
| `nums.py` and reduction policies | Formats, packing, accumulation, scales, rounding, clipping, readout and domains of validity |
| `config.py` and extracted facts | Independent storage and command evidence and any disagreements |
| The ISA and its controller declarations | Host machine and reset assumptions, instruction-to-RTL joins, ranges read or written, controller state and launch effects |
| Publication ABI in `sw.py` | Image format, named outputs, address spaces and completion evidence |
| `kernels/` and `provenance/` | Expert source pins, licenses and measurement identities |

Pass the spec directory as the target. The command `merlin design export`
also writes a portable `command-binding.json` under the chosen output directory.
Merlin reads that export as data. Only bundled designs can run Python builders.

The [binding loader](../src/merlin/contracts/isa/command_binding.py)
joins decoded RTL commands to ISA instructions by mask and value. The
[controller resolver](../src/merlin/contracts/isa/controller.py) reads
configuration selectors, host reads and writes, mapping stages, operation
templates and loop declarations. A transfer referencing the last configuration
of a particular bank selects that bank's stride. An ambiguous bank fails binding.

Gemmini binds physical arrays in [config.py](../examples/designs/gemmini/spec/config.py) and declares operand roles in [isa.py](../examples/designs/gemmini/spec/isa.py). The loader checks the banks, row count and width against RTL. It recognizes loop commands but records an unresolved effect when the internal transfers cannot be proved. [Controller evidence](../examples/designs/gemmini/controller-effects.md)

The [shared analysis tests](../tests/integration/tools/cca/test_shared_analysis.py)
deny access to publication readers. Register histories and block-scaled storage
dependencies still come from the decoded stream. Inspect `register_dependencies`
for reaching writers and bypassed readers. Inspect `block_scaled.witnesses` for
paired codes and scales. Missing fences, an unknown operation, or an incomplete
path can invalidate a witness. A host-writable scale register needs a complete
physical stream to rule out intervening scalar writes.

A new design must map operands to address units, dimensions, state selectors,
bank and slot lifetimes, completion rules and numerical modes. Existing protocols
can reuse the [shared block-scaled graph](../src/merlin/tools/cca/block_scaled.py)
and [register history](../src/merlin/tools/cca/registers.py) with different names.
A new storage protocol needs corresponding shared semantics or independent RTL
evidence. Encoding bits alone cannot distinguish an enqueue from a completion.

For external compiler evidence, the declared format selects a shared
[word image](../src/merlin/tools/cca/word_image.py) or
[block object](../src/merlin/tools/cca/block_object.py) reader. A publication cannot
supply Python callbacks. Unsupported formats need a reader and verification tests.

To inspect the exact source inputs before building, point the CLI at a local checkout.
It reads the pinned Git objects, verifies the license and writes a digest for each file.

```sh
merlin cca experts examples/designs/atlas/kernels/baremetal.json --checkout "$ATLAS_NPU" --out out/experts/atlas
merlin cca experts examples/designs/mx_gemmini/kernels/micro-mx.json --checkout "$NPU_EXPLORATION" --out out/experts/mx
```

Source inventory, successful assembly and complete lifting are separate counts.
Tutorial 07 records the source, machine input and lift for each built fixture.

Run `python -m pytest -q tests/unit/test_no_target_names.py tests/unit/tools/cca/test_stage_boundary.py`.
The first check covers shared code, catalogs, agent prompts and tutorial helpers. It
also checks that design executables resolve inside their spec. The check detects
names and ISA literals. Review numerical constants and memory or protocol assumptions
separately. A test fixture, a historical label and an experiment selecting a design
can identify that design. None supplies implementation knowledge to a shared pass.

## What an observation means

```text
spec + RTL facts + command binding     placed program + compiler artifacts
             |                                         |
host instructions → command words ← physical projection of checked schedule
                          |
                  decoded forms and operands
                          |
          host intervals, local rows, channels and waits
                          |
          witnessed consumers and unresolved effects
                          |
             compare with a pinned expert
                          |
     transformation → admission → fresh binary → output and timing
```

The selected design supplies instruction fields, possible mapping stages, elementwise mappings, numerical policies and tile geometry. The binding associates RTL decode patterns and storage facts with reads, writes, configuration, transfers and loop launches. A new encoding needs a unique join. A new execution protocol needs an effect model. A host outside the supported scalar machine also needs an interpreter. Missing producer values, ambiguous paths and incomplete effects stay visible.

The `schedule` section in `analysis.json` uses issue order. Inspect `compute` for the observed form, first payload fields and possible mapping stages. Multiple mappings can share an instruction. Check the actual controls and select the numerical policy separately. `communication` counts requests and completions by channel. `local_dependencies` counts resolved producer and read pairs and includes bounded examples. Inspect the full lift at the listed event IDs. A read crossing unknown storage has no complete edge. MX loop interiors are derived from the bound controller model. They are not individually retired host instructions.

`replicated_bodies` requires a periodic group of distinct PCs repeated in the same order over a complete observed leaf loop. This suggests unrolling. The source loop and pass history can be ambiguous. `alternating_buffers` requires four A/B/A/B transfers of one named operand, disjoint slots, compatible configuration, complete block consumers and interleaved issue and use. It establishes logical lifetimes. Actual overlap needs timing evidence. An empty list can mean that the path or declaration was insufficient.

## Compare before and after emission

For the following commands, set `case_dir` to a dense grade's case directory containing `forward.elf` and `compile/`. Use the directory for the promoted Figure 10 workload or the wide variant from the local replay. Set `bank` to its evaluator-prepared catalog and `work` to a fresh output directory. The arguments below describe one signed INT8 [16,2048] by [2048,2048] product.

```bash
target=examples/designs/gemmini/spec
facts=out/tools/circt/gemmini
merlin cca query --expert-catalog "$bank" --expert-id paper --facet dependencies --limit 2
merlin cca schedule --commands "$case_dir/compile/ir/2-commands.mlir" \
  --entry gemmini_device_0 --target "$target" --facts "$facts" \
  --expert-catalog "$bank" --expert-id paper --out "$work/plan"
merlin cca lift --elf "$case_dir/forward.elf" --entry gemmini_device_0 \
  --target "$target" --facts "$facts" --compile-dir "$case_dir/compile" \
  --buffer a0=lhs:32768 --buffer a1=rhs:4194304 --buffer a2=output:131072 \
  --max-events 100000 --out "$work/lift"
merlin cca analyze "$work/lift" --expert-catalog "$bank" --expert-id paper --out "$work/comparison"
```

`cca schedule` uses the independent counted matrix verifier. Its command ordinals refer to scheduled instances. The issue stream also includes fences and configuration. The emitted binding matches the placed ABI, selected operands, generated ISA and binary command order. A local CLI comparison produces local evidence. The evaluator uses a successful `cca_analyze` broker record with a bound catalog for qualification. The broker also supports `cca_query` and `cca_schedule` when granted. A query checks the catalog, analysis and program hashes and returns up to 16 record excerpts. The input analysis itself is loaded in full.

### Recovering loops and storage from an executable

The [inverse analysis](../src/merlin/tools/cca/inverse.py) works from the saved lift and an ordered tensor contract. To prepare a reference, pass the contract at analysis time so the logical reconstruction is included in the pinned analysis. Re-lift binaries with an older spec snapshot to obtain the additional fields. An existing catalog entry alone cannot supply missing operand events.

* `layouts` groups named, bounded transfer origins by geometry. For a declared permutation and divisible tile sizes, CCA inverts physical offsets to logical coordinates. It reports both byte traversal and logical traversal. Repeated views, ambiguous buffer ownership and unsupported regions can leave this list incomplete.
* `spatial` follows a dense stationary RHS from the corresponding transfer, through the weight preload and products, to the accumulator and final host store. It checks each input coordinate, tail extent, reduction continuation and output tile. A resident-state product must have an earlier weight producer. The current inverse supports the zero-seeded dense MK, KN, MN case and the Gemmini resident-state protocol. Its claim covers coordinates. Numerical results require independent execution.
* `order.outer_to_inner` factors an observed sequence into constant-stride loops. The reconstruction checks every block. Irregular sequences retain the ordered digest. Collapsed loops can have several equivalent source factorizations. A separate `replicated_bodies[].affine_fields` entry requires exact progression across both distinct sites and observed trips.
* `lifetimes` uses inclusive issue intervals from a local write to the final resolved read of each written row version. It reports the peak over observed uses. Allocation, reservations, unresolved reads, physical bank conflicts and unobserved controller activity require separate evidence. `protocol` counts resolved issues and outstanding work by following declared completions. `pipelines` measures issue spacing and reuse slack in commands.
* `compute` retains stage candidates after checking selectors and constants. `vectors` uses access formats, architectural storage spans, element widths and instruction coverage predicates. Logical element counts do not measure hardware utilization. MX direct launches require the validated code and scale graph before CCA selects an operand family.
* The design snapshot includes hashes of the actual source files. The ISA and encoding determine the binary join. Configuration defines geometry, the software interface describes mappings and timing, and the numerical spec supplies formats and policies. A newly introduced controller needs semantics for its effects and completions.

After lifting a checked compiler, compare the product sequence against the schedule and a pinned reference. Use the final commands stage recorded by this compilation. The numbered filename changes with pass count.

```bash
merlin cca schedule --commands "$commands" --emitted "$work/lift" \
  --entry gemmini_device_0 --target "$target" --facts "$facts" \
  --expert-catalog "$bank" --expert-id paper --out "$work/checked-plan"
merlin cca query --expert-catalog "$bank" --expert-id paper --facet spatial
```

The emitted check uses a previously bound lift. It requires exact schedule, routine, binary, contract and target identities and equal ordered coordinate digests. The separate expert comparison may legitimately report a different traversal. For the Figure 10 replay, the compiler order is 32 N panels, 128 K steps and 4 inner N tiles. The paper uses 16 N panels, 128 K steps and 8 inner N tiles. Both cover 16,384 products. The maintained [transformation catalog](../lib/transformations/catalog.json) declares observation families and expected changes in its `cca` fields.

### Dispatch and timing

```bash
merlin cca graph --source "$placed" --out "$work/placement"
merlin cca graph --source "$placed" --design gemmini --compile-dir "$mixed" --replay "$mixed_lift" --out "$work/bound"
merlin cca graph --source "$placed" --design gemmini --compile-dir "$mixed" --facts "$facts" \
  --probe-steps 48000 --out "$work/direct"
merlin cca lift --image "$compiled/program.bin" --compile-dir "$compiled" \
  --image-emitter "$ATLAS_EMIT" --image-run "$run_dir" --target examples/designs/atlas/spec \
  --facts "$MERLIN_ATLAS_FACTS" --out "$work/atlas"
```

The first graph uses the shared placed-program verifier. Branch and loop scopes keep their own SSA numbering. Group candidates require backend admission. The second command adds Gemmini mixed host, object and schedule checks. Optional replay joins the selected symbol to evaluator-provided execution evidence by rebasing ABI pointers and checking the ordered PC, word and operands. The total count of executed graph calls stays unset. A lexical site can execute multiple times or never run.

The third command checks the direct convolution contract against the placed body, including geometry, bias, the pointwise view, scale groups and ReLU. With `--facts`, CCA also follows each direct entry in the verified device object. This follows jumps into shared routines. The instruction budget applies per entry. `evidence.probe` counts commands and unknown operands across the observed path, even when the lifter retains only 128 detailed events. Addresses come from synthetic ABI buffers. A `direct_contract` stays in `uncovered_symbols` until its physical schedule has independent verification. Rolling schedules require raw output or unit scaling without ReLU.

The Atlas run directory is a Penguin `run-0` or `run-1` beside `compiled/` with a common parent experiment's `results.json`. The [timeline reader](../src/merlin/tools/cca/timeline.py) checks the image, dynamic PCs, delay slots, DMA addresses, waits and cycle totals. For this harness, it follows the graph dependencies, reads the tiled input bytes and evaluates ordered BF16 products and unity-scale FP8 packing under the declared policies. The entire DRAM image must match, including the intermediates, gaps and 4 KiB guard. A pair also requires identical output image digests. The count of half-open DMA and compute interval intersections measures neither stall cycles nor speed. Timing reports rely on the evaluator's simulator identity.

### Workload identity

A catalog entry contains a relative `analysis` path, `analysis_sha256`, `program_sha256`, `scope` and optional `contract`. Use `cca analyze --contract FILE` for a declared candidate interface. A declaration cannot replace a conflicting compiler contract. [The validator](../src/merlin/tools/cca/workloads.py) checks the following forms.

* `matmul` uses ordered MK, KN and MN tensors. `conv2d` uses NHWC, HWCF and NHWF tensors and a `window` with two strides, two dilations and top, left, bottom, right padding. `seed` is zero, bias or accumulator. A nonzero seed adds a read-only INT32 vector or full output-shaped tensor before the result. `readout` is full INT32 or signed INT8 with explicit `scale_bits` and `relu`.
* A tensor declares name, shape, dtype and access. Optional `packing` specifies an axis permutation `order` and a divisible `tile` per logical axis. The outer indices precede the inner indices. For example, a logical [64,2] scale matrix stored as [2,64] uses `{"order":[1,0],"tile":[1,1]}`.
* A grouped INT8 exit uses `{"group_columns":16,"scale_bits":[1065353216,1056964608,1048576000],"relu":true}` for 35 columns at scales 1, 0.5 and 0.25. The last three columns use the third scale. Direct Gemmini checks that store tiles never span groups.
* `mx_matmul` uses E4M3 A, E8M0 A scales, E4M3 B, E8M0 B scales and a BF16 result. `mx_requantize` takes BF16 and writes codes and scales. Both declare a block size, zero seed and policy digest. `connected` carries ordered nodes and observable outputs, with matching tensor names, types and packing on each edge. `native_graph` identifies a checked backend request by exact digest. This conservatively distinguishes differently serialized graphs.

### Target checks

* For a mixed Gemmini invocation, put the trusted gemmini-mlir checkout on `PYTHONPATH`. Pass `--compile-dir` containing `mixed.json`, `--compile-input` with placed MLIR and the selected device symbol with its ordered buffers. `--compile-timing` selects a pinned report and replays its call window. Nested matrix paths use `--compile-inputs` with the exact input NPZ. [Runnable examples](../tests/integration/tools/cca/test_gemmini_mixed.py) cover the matrix and rolling convolution routes. Rolling comparison reports fence changes and the added ring storage.
* For Atlas use `--image program.bin` with Atlas facts. Supply `--compile-dir` and a trusted local `--image-emitter` for the checked native map. The [image replay](../tests/integration/tools/cca/test_atlas_native.py) checks delay slots, control transfers and DMA order. The broker does not accept an arbitrary emitter executable.
* For the [connected MX publication](../tests/integration/tools/cca/test_mx_connected.py) lift `declared-layout.elf` from `main` and use its containing directory as `--compile-dir`. The caller constructs register and stack arguments. Inspect `block_scaled.capacity`, `block_scaled.dependencies` and `block_scaled.witnesses`. The direct E4M3 profile requires explicit completion and aligned scratchpad ranges. The observed port record lacks an ELF digest. Keep it separate from timing qualification.
  The connected binding checks every traced DMA address and requires one write per output byte. `compiler.trace_outputs` records five buffer sizes and hashes. The first BF16 reference uses tile order. CCA restores logical order for the two FP8 code buffers and transposes each group-major scale buffer before comparison with its pinned reference. A trace without byte values cannot supply this evidence.

## Qualify a broker citation

The evaluator supplies trusted single-case dense grades from a pinned cold Annotated Spike run using `--word-poison --verify-command-schedule --keep-artifacts`. Each directory must retain its harness, capture and timing evidence. Supply both optional gsim reports to compare RTL call cycles. The output directory must be new.

```bash
merlin cca qualify "$analysis" --broker-log "$log" --citation "$citation" \
  --candidate "$cited_lift" --target "$target" --facts "$facts" \
  --before "$before" --before-grade "$before_grade" --before-rtl "$before_rtl" \
  --after "$after" --after-grade "$after_grade" --after-rtl "$after_rtl" \
  --out "$work/qualification"
```

The evaluator re-lifts both ELFs, reproduces the selected library pass, runs its checker, checks the per-buffer coverage, and binds the saved numerical and timing receipts. Read `mechanism.verified_change` separately from the cycle delta. A negative delta means fewer cycles. The supported offers are `operand_residency`, `load_issue_order`, `transfer_width` and `array_residency` on a single counted dense invocation. The Figure 10 pairs exercised the first two end to end. The grade and broker log are trusted evaluator records. The check does not establish that an author learned a change from a citation.

For the local Figure 10 replay, the promoted compiler and the two new schedules used the same signed inputs, golden outputs and cold-call harness. All three passed execution checks. The starting compiler reproduced the promoted ELF. All schedules issued 16,384 products, 128 stores and two fences.

| Catalog passes in order | LHS requests | RHS requests | KiB requested before first compute | Annotated Spike modeled cycles | gsim call cycles |
|---|---:|---:|---:|---:|---:|
| widen_loads | 1,024 | 4,096 | 160 | 921,061 | 1,009,188 |
| reuse_operands, widen_loads | 32 | 4,096 | 160 | 852,457 | 939,323 |
| reuse_operands, widen_loads, overlap_loads | 32 | 4,096 | 33 | 630,669 | 728,562 |

The [retained-pair test](../tests/integration/tools/cca/test_qualification.py) checks the first step and rejects a swapped grade and RTL receipt. The timing model reports its qualification as unestablished. Results apply to this single device configuration and workload.

`command_pipeline.isolated_command_insertion` checks a stronger claim than a change in traffic. For the supported dense rewrites, both arms must share a host graph and initial command digest. Removing the cited entry must yield the baseline pass sequence. CCA replays the surrounding passes on each arm and checks their IR. This matters when operand reuse changes the input to widening. The result isolates the command pipeline edit. Timing still describes the entire generated binary.

### Rebuild the three Figure 10 candidates

Run from the Merlin worktree in its development environment with the prepared public panel, pinned Annotated Spike build and gsim emulator. Set `work` to a fresh absolute directory. The compiler scaffold and the catalog are the same for all three builds. The only requested change is the list of command passes.

```bash
set -eu
panel=out/experiments/gemmini/gemmini-scheduling/preparation/figure-10/dense/development
export MERLIN_DENSE_PANEL_BUNDLE="$PWD/$panel/bundle"
python - "${work:?set work to a fresh directory}" <<'PY'
import json
import sys
from pathlib import Path
from merlin.oot.repository import scaffold

for arm, passes in {
    "wide": ["widen_loads"],
    "retain": ["reuse_operands", "widen_loads"],
    "overlap": ["reuse_operands", "widen_loads", "overlap_loads"],
}.items():
    root = Path(sys.argv[1]) / arm / "oot"
    scaffold.create(root, target="gemmini", flavor="xdsl", levels=["commands", "isa"],
                    design=Path("examples/designs/gemmini/spec"), input="merlin.placed")
    pipeline = {"schema": "merlin.oot.pipeline", "passes": [
        {"name": name.replace("_", "-"), "after": "commands", "library": "dense." + name}
        for name in passes
    ]}
    (root / "dialect/transforms/pipeline.json").write_text(json.dumps(pipeline))
PY
for arm in wide retain overlap
do
    path="$work/$arm"
    python -m merlin.oot grade-panel "$path/oot" --kind dense --panel "$panel/panel.json" \
        --fidelity cycle-approx --timeout 180 --verify-command-schedule --word-poison \
        --keep-artifacts --out "$path/grade" --verdict > "$path/grade.json"
    elf="$path/grade/candidate/000/forward.elf"
    digest=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["artifacts"][0]["sha256"])' "$path/grade.json")
    merlin runtime run-elf "$elf" --target gemmini --engine gsim --sha256 "$digest" \
        --timeout 600 --out "$path/rtl"
done
```

Use each run's own ELF, execution and timing records. A fresh run needs its own broker record for qualification when the cited lift changes.

### Require evidence of a complete command stream

The oracle's ordinary verdict tests consistency of the observed prefix. For a gate on a RoCC kernel, use the stricter mode.

```bash
merlin cca oracle --elf "$elf" --trace "$commits" --target "$target" --facts "$facts" \
    --entry main --follow-trace --require-exact --out "$work/oracle"
```

`exact_command_match` requires a completed path and at least one command. Every matched PC must have a word and the operands must be known on both sides. A host-only program can return successfully while failing this accelerator gate. Keep the count of decisions supplied by the trace. An exact observed path says nothing about unvisited branches.

### Measure the incremental benefit to a compiler author

The [expert access pilot](../examples/experiments/pilots/cca-on-vs-off.yaml) compares two authors on the same frozen compiler. Prepare a verified expert catalog and pass it as MERLIN_EXPERT_CATALOG. Start both arms with the same run and commit. The broker exposes the catalog only to the arm granted CCA. Compare verified performance and time spent after the initial grade. This pilot measures access to the tool. It does not establish that a particular finding caused a speedup.

### Give the author a checked proposal

Use a trusted, passing dense development verdict from `grade-panel` with `--verify-command-schedule --keep-artifacts`, the pinned Spike timing engine, and one executed counted matrix invocation per selected case. Keep its output tree in place. The verdict references the actual ELF, command schedules and timing records. The expert catalog needs an analysis with a workload contract.

```bash
merlin cca advise --grade "$grade" --target examples/designs/gemmini/spec \
    --facts "$MERLIN_RTL_FACTS" --expert-catalog "$MERLIN_EXPERT_CATALOG" \
    --expert-id paper --out "$work/advice"
```

The default orders public cases by measured cycles, checks the chosen invocation and skips matrix schedules above the issue budget. A direct convolution requires a verifier from the selected spec. This saves projecting every schedule before choosing one. The order estimates exposure only. It gives no estimate of the improvement from a rewrite. Use `--case matmul:1x2048x47` to pin a case. The output directory holds `lifted.json` and `advice.json`. The latter contains a digest of the advice payload, including the lift digest. Use `--observations-only` to omit pass decisions and proposal checks. Advice and broker analysis have separate citations.

Read the records in order.

1. Check the target, operation and workload scope. Different shapes allow a hypothesis about issue order. Only matching contracts get per-tensor traffic deltas.
2. Compare the checked schedule with the graded executable. Inspect input requests, bytes, unique intervals and product order. An accelerator command count alone cannot establish operand identity.
3. Inspect each pass. A compiler-reported decision explains its own heuristic. The command change flag and the before and after summaries show what changed on this routine.
4. Inspect each library probe. Eligibility comes from the target catalog. An eligible transformation can refuse a premise, or return the unchanged program. The checker can accept a proposal that leaves the measured property unchanged. Check for added traffic when the prefix shrinks.
5. Emit a new compiler candidate. Repeat the numerical check, executed command comparison and matched timing. Starting compute earlier in issue order cannot establish physical overlap or speedup.

### Verify what reached the next binary

`merlin cca analyze` writes an `opportunities.json` index alongside `analysis.json`. Each row points to its observation with a JSON Pointer and the same citation used in the broker log. Follow the pointer for the full witness. Check the path and operand coverage, comparison scope and any unresolved effects before reasoning about a lifetime. A paired observation describes the two supplied programs. Timing of those programs cannot qualify a new rewrite. A route lists a maintained checker and test when available. An empty route list means there is no catalog mapping for this observation. A target can still name a specific check, such as the Atlas image map.

For an automatic brief, keep its evaluator-owned advice directory, brief, case grades and pinned inputs. The following invocation replays the offered advice and compares it with a new measured compiler. Supply the full digest printed after `CCA citation` in the brief.

```bash
merlin cca reconcile --directory "$advice_dir" --brief "$brief" --citation "$citation" \
    --before-grade "$initial_verdict" --after-grade "$candidate_verdict" \
    --target examples/designs/gemmini/spec --facts "$MERLIN_RTL_FACTS" \
    --expert-catalog "$MERLIN_EXPERT_CATALOG" --out "$work/review"
```

The CLI verifies the original lift, proposal checks and rendered evidence. It re-lifts both ELFs, checks input and output traffic, and requires matching capture bytes, harness, timing domain, workload and target. Supply both `--before-rtl` and `--after-rtl` to compare pinned gsim replays of the same ELFs. Inspect `reconciliation.json` for the measured change and the separate command IR equality test. A shorter prefix with different IR can result from several passes. For a claim about an isolated library insertion use the stricter pipeline check in `cca qualify`. The two citation types have different evidence requirements.

## Inspect the analysis phase

Both `merlin cca analyze` and `merlin cca advise` write `cca.mlir`, `phase.json` and a local
`phase.html`. The MLIR module is an analysis view. It uses generic operation syntax
and requires unregistered dialects enabled. A static site is an SSA value. Multiple
dynamic issues at one PC share that value. The module records coverage, observed
compute groups, layouts, host loops, communication and sampled dependence edges
with issue numbers. A missing completion attribute leaves completion unknown.
The module has no executable lowering. The sidecar records the source report digest, target evidence,
program identity, available workload contract, mapping and layout examples,
dependencies, communication, numerical policy, passes and coverage. Open the
full report for intervals beyond the samples. An analysis also writes
`opportunities.json`. Follow each observation's JSON pointer into the exact
`analysis.json` identified by its digest. The citation names the observation.
The authoring broker's issue log provides separate evidence of delivery.

The index includes a `review_order` of citations with a checker or a library route.
Paired evidence precedes hypotheses. A known increase in ring storage breaks a tie
against a candidate. This ordering and the choice of which workload to inspect
serve different purposes. Neither licenses a rewrite. Each [catalog entry](../lib/transformations/catalog.json)
owns its preconditions, storage, observable change, costs, checker and test. A
metric comparison can declare quantities to preserve and overheads to watch.

### Follow the retained files

For a counted command compilation, use the phase output and exact lift from the
same invocation. Supply only trusted local directories. The tool never follows
a program directory from an input report.

```bash
merlin cca stages --phase "$work/analysis" --lift "$work/candidate/lifted.json" \
  --compile-dir "$case_dir/compile" --binary "$case_dir/forward.elf" \
  --program-dir "$program_dir" --lower-dir "$lower_dir" --out "$work/stages.json"
```

| Producer | Retained artifacts |
| --- | --- |
| PyTorch and model2MLIR capture | `program.py`, `source.pt2`, `pytorch.fx.py`, `torchao.fx.py`, `deployed.fx.py`, `program.pt2`, `model.mlir` |
| Frontend inspection | Received, validated and prepared MLIR, available through `merlin frontend inspect` |
| Global optimization | `normalized.mlir`, `transform-NN-<pass>.mlir`, `transformed.mlir`, optional `placement-input.mlir` |
| Dispatch grouping and placement | Placement and search JSON, `input.interface.mlir`, `input.program-schedule.mlir`, `host.graph.mlir` |
| OOT lowering and scheduling | Recorded before and after MLIR for each retained pass, commands, generated ISA and LLVM stages |
| Code generation | Object and linked executable. The executable is the source of the lift |
| CCA | `cca.mlir`, `phase.json`, `phase.html`, analysis and opportunity index |

Enable FX and export retention at capture and `--stages --check each` at lowering.
No pass snapshot is invented when stages were combined. The inventory distinguishes
`matched` (equal to a recorded digest), `inventory_only` (hashed now), `not_retained`
(absent under a supplied root) and `not_supplied` (root omitted). Hash agreement is
relative to the supplied records. A new analysis of a historical lift neither
re-executes the program nor qualifies it against a new spec.

A route in the index is a lead. Inspect the library contract, then run the
checker on the candidate. Check the next binary independently. Report the
numerical result and cycle change for a matched invocation even when the
proposed mechanism is absent. A shorter prefix can increase traffic, grow
code or increase storage pressure.

```bash
merlin cca contracts --entry dense.overlap_loads
merlin cca contracts --entry spatial.grouped_rolling_window
```

Count distinct executed command sites separately from interpreted scalar
steps. Neither is the byte size of the executable. Peak live rows refer to
resolved definitions and their observed reads. Unknown reads limit the
estimate. For alternating slots, inspect the four load, wait and first-read
edges in `pipelines`. A wait on the wrong channel blocks the witness.
Retirement of a consumer and physical overlap need independent evidence.

### When equal traffic hides a difference

Run `merlin cca analyze` on two lifts of the same checked workload. Inspect
`load_windows` in the phase or request the `load_windows` facet of a pinned
expert. Each window records the scratchpad row bands touched by a request
(row divided by the target's rows per bank), changes of that set in issue
order, the longest run with the same set, and the distance in commands from
load to first read. The examples include load and consumer event numbers.
A transfer crossing a boundary counts toward each band it touches.

The `operand_staging` comparison requires equal multisets of buffer-relative
ranges and transfer configurations, full accounting of requests for that
input, and reads covering every block. Conditional paths, unknown operands,
unresolved local reads and effect barriers suppress the comparison. The
witness can distinguish identical band counts with different access order.
It does not establish physical bank service, a safe rewrite or a speedup.

For example, in a frozen Gemmini compiler we kept lookahead and loop grouping
fixed on a 1 × 2048 × 113 product. Both variants sent 256 RHS requests to each
of two bands, with a median first read distance of 12 commands. Changing
placement increased band switches from 3 to 255 and reduced the longest run
from 128 requests to 2. The same warm call took 36,596 and 29,896 gSIM cycles.
Recheck the schedule, producer and reader addresses, resource limits, outputs
and cycles for each new workload. Maximizing switches is not a cost model.

### Test a checked weight placement change

For an eligible single-M-tile matrix schedule, append this entry after widening
and load ordering in the generated compiler's `dialect/transforms/pipeline.json`.

```json
{"name": "stage-weights", "after": "commands", "library": "dense.stage_weights"}
```

The pass moves the weights of successive K slices to alternating banks in the
right operand's half of the scratchpad. It keeps the order of all commands:
loading the next slice before the current one's products is the job of
`dense.overlap_loads`, so run that first.
The mapping must expose an even bank count of at least four, two free banks
and a uniform slot pitch. Each slice keeps its own rows. Explicit completion
edges, other consumers and unsupported layouts leave the program unchanged.
Inspect the transformation and run the example with the following commands.

```bash
merlin cca contracts --entry dense.stage_weights
python -m pytest -q tests/unit/compiler/target/test_weight_staging.py
```

A positive probe requires the same ordered weight requests and product
traversal, equal input traffic and more switches. Check `decoded_bands` and
`same_command_ir_as_proposal` in the reconciliation report. A checked proposal
can still be slower. Use a matched whole-call measurement before promotion.

### Automatic reviews

Use the [expert access pilot](../examples/experiments/pilots/cca-on-vs-off.yaml) to vary access. A separate treatment is needed
to opt into checked evidence in a single-arm study. Explicit study arms
control their own treatment. A direct compiler configuration without a
`feedback` field selects automatic evidence when it grants CCA, has checks
or higher, binds a single expert, target and facts, and measures a retained
public dense panel with executed schedule verification. An explicit
`feedback: []` disables this default. Add the transformations grant for
checked proposals. A valid grade, target binding and verified expert are
still required to produce evidence.

The initial review considers public cases in descending order of measured runtime.
With admission enabled, CCA moves to the next case only if every matrix probe
completed and none demonstrated its expected effect. An empty menu, refusal,
coverage change or traffic trade-off cannot justify skipping the case. Once
CCA returns a brief it keeps that case fixed for subsequent clean, passing
measurements. Unchanged binaries are skipped. The budget counts every
diagnosis, including skipped cases and failures. It allows three attempts
and checks a soft 45 second limit between calls. Interactive tools remain
available. Final tiers never supply feedback.

Each JSON session in `broker/cca-advice` records the time, attempted cases,
probe results, selected ELF, citation and the text returned to the broker.
An unavailable review is recorded separately. Check author logs separately
for receipt and use of the brief. A checked proposal can be tested without
starting an author session. Grade the same public panel with the original
compiler and a copy with the proposed pass, retaining both sets of artifacts.
For a matching weight staging proposal, run

```sh
merlin cca qualify-review --session "$session" --round 0 --proposal dense.stage_weights \
    --before-grade "$initial_verdict" --after-grade "$candidate_verdict" \
    --target examples/designs/gemmini/spec --facts "$MERLIN_RTL_FACTS" \
    --expert-catalog "$MERLIN_EXPERT_CATALOG" --out "$work/qualification" \
    --before-rtl "$before_replay" --after-rtl "$after_replay"
```

The check reproduces the citation, requires a distinct emitted ELF and an
exact match with the proposed command IR, and checks the decoded effect.
Use a fresh output directory for each comparison. Supplying both RTL receipts
adds a measured delta. Omitting both leaves the RTL delta null. A positive
delta is a regression. The receipt records the expert's workload scope.
A different workload supplies a hypothesis only. Use `cca reconcile` for
alternative implementations and source-only proposals.

### Before spending an author budget

1. Freeze a compiler commit and the public and held-out rosters. Prepare the
   study and inspect the doctor log for the control's hidden catalog and the
   treatment's bound target. A successful `study --plan` checks configuration
   only. Run the seed gates, including the functional panel for convolution.
2. Grade the public objective with retained binaries. Reproduce a brief and
   check the actual case, workload scope and cost in the session. For a
   matched convolution, compare the requested bytes for each tensor over
   identical unique ranges. A reference compiler can serve as a controlled
   comparison. Record its origin separately from hand-written expert kernels.
3. Require a positive replay and a negative control. For dense command passes,
   replay the checked change and verify that resubmitting the unchanged
   binary fails. For convolution, ordered execution and a traffic improvement
   alone leave grouping unestablished. Use the independent rolling verifier
   on a pair with a published row schedule to test that mechanism.
4. Use the same compiler revision and timing baseline in every arm. Keep final
   cases out of feedback. Report the measured pass effect separately from the
   effect of giving authors access to CCA.

### Target qualification

| Evidence | What the target must specify | A reason to withhold a claim |
|---|---|---|
| Instruction identity | Opcode, operand fields, enabled forms, register files and encoding units | Multiple legal forms or unknown fields |
| State | Configuration bank, reaching definition, reset and persistence across calls | A stride reads an unresolved load context |
| Compute | Tile dimensions, mapping, dataflow, accumulation, vector or slot ownership | Multiple mappings fit the same encoding |
| Traffic | Address spaces, width, strides, layout, padding, local rows, bank and alias rules | A write can clobber a retained tile |
| Ordering | Channel, queue, wait and fence scope, completion and release | Issue order cannot establish retirement |
| Numerics | Formats, reduction order, bias, scales, rounding, saturation and readout | Same shape with another output contract |
| Program | ABI, selected calls, branches, delay slots, controller loops and host effects | Unvisited branch or unknown loop interior |
| Performance | Pinned execution model, harness, captured bytes and timing window | Different input, simulator or warm-up |

For Gemmini follow `spec/isa.py` into `spec/isa_encoding.py`. For example,
a move-in's declared host read references the last load configuration in a
particular bank. The verifier reads that reference directly. Use `config.py`,
`sw.py`, `nums.py`, `isa.py` and the extracted hardware facts for the
rest of the contract. A new target can reuse existing semantics only where
the decoder and effect handlers represent its behavior. Qualify each novel
effect with a known positive, a missing optimization and a rejected trace.

### Recheck convolution, Atlas and MX pairs

For a separate convolution comparison, use a prepared convolution panel. The experiment
continues both arms from the same frozen dispatch compiler using
`--continue-from RUN REF`. Qualify the compiler on the full functional panel
and the selected direct convolution before authoring. Only the treatment
receives CCA. The [rolling verifier](../src/merlin/verification/rolling.py) checks
the declared row-transfer ABI against decoded commands. With a retained public
grade, use `advise` and `reconcile` as above. The direct path verifies one
unconditional call, its placed interface, schedule, ABI, executable, ordered
commands and operands. It compares tensor traffic only over identical
attributed logical ranges. The proposed grouping is checked on transport IR.
Changes in total command counts alone cannot establish emitted grouping.

The following commands consume trusted evaluator publications. The rolling
command relinks the shared harness, so supply only a trusted local harness.
It requires a native `rolling` and `rolling_grouped` build, `interface.mlir`,
`capture.S`, `capture.bin` and `harness.c` in the same parent directory. Add
both RTL receipts with `--before-rtl` and `--after-rtl` for a matched gSIM check.
Atlas re-emits each image with the selected emitter and checks the two
retained Penguin runs. MX accepts a reload and a resident assembly variant
of the same checked connected publication. Pin both uncompressed trace
digests independently. The MX check establishes the missing transfer and
output bytes. It leaves timing unmeasured.

```bash
merlin cca rolling --root "$forward" --target examples/designs/gemmini/spec \
  --facts "$MERLIN_GEMMINI_FACTS" --out "$work/rolling"
merlin cca image-dma --target examples/designs/atlas/spec --facts "$MERLIN_ATLAS_FACTS" \
  --before "$MERLIN_ATLAS_CONNECTED/width-64-mandatory" --after "$MERLIN_ATLAS_CONNECTED/width-64-optimized" \
  --emitter "$ATLAS_EMIT" --out "$work/atlas"
merlin cca scale-residency --target examples/designs/mx_gemmini/spec --facts "$MERLIN_GEMMINI_MX_FACTS" \
  --publication "$MERLIN_MX_CONNECTED/narrow" --before "$MERLIN_MX_PAIR/reload" --after "$MERLIN_MX_PAIR/resident" \
  --before-trace "$reload_digest" --after-trace "$resident_digest" --out "$work/mx"
```

## Rebuilding integration evidence after a design change

Keep the original publications intact. Use trusted inputs and new output directories.
The mixed replay requires a compatible sibling backend on the Python path and both
functional and timing simulators. It verifies the placed matrix program, rebuilds its
command pipeline, lowers the received convolution again and links new executables.

```sh
export PYTHONPATH="$PWD/src:$PWD/../gemmini-mlir:$PWD"
export MERLIN_GEMMINI_REPLAYS="$work/mixed"
python tests/integration/designs/gemmini/replay_mixed.py \
  "$captures" "$MERLIN_GEMMINI_REPLAYS"
pytest -q tests/integration/tools/cca/test_gemmini_mixed.py \
  tests/integration/tools/cca/test_paired.py::test_rolling_group_pair
```

Here `captures` contains the original `oot-commands-integration` and
`rolling-command-replay` harnesses. Set `MERLIN_GEMMINI_FACTS` to the matching CIRCT facts.

For the connected publication, set `original` to the trusted directory containing
`profiles`, `narrow` and `square`. The command re-executes both linked binaries
and checks the new command stream against the published invocation, physical
program and five output buffers. It records separate digests for Spike, its
extension and the parameter file. The retained RTL port projection has no ELF
digest and cannot establish timing.

```sh
export MERLIN_MX_CONNECTED="$work/connected"
python tests/integration/designs/mx_gemmini/replay_connected.py \
  "$original" "$MERLIN_MX_CONNECTED" "$MERLIN_GEMMINI_MX_FACTS"
pytest -q tests/integration/tools/cca/test_mx_connected.py
```
