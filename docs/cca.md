# Common compute abstraction

CCA lifts accelerator commands from an expert implementation and a compiler
build. It traces each operand back to the transfer or configuration that
supplied it. Use that evidence to propose a compiler change, then check the
new executable.

```text
expert ELF or image ──► lift ────┐
                                 ├─► compare uses and transfers ──► try a rewrite
compiler output ──────► lift ────┘                                      │
       ▲                                                                │
       └────────── check emitted commands, outputs and cycles ◄───────────┘
```

[Tutorial 07](../examples/tutorials/07-cca.ipynb) ·
[Inspect a schedule before emission](cca-schedule.md) ·
[Transformation catalog](../lib/transformations/catalog.json)

## The design boundary

The [binding loader](../src/merlin/contracts/isa/command_binding.py) joins
decoded RTL commands to ISA instructions by mask and value. For example, a
Gemmini move-in reads its stride from the last load configuration of a
particular bank. An ambiguous bank prevents a verified binding.

| Input | What it establishes |
|---|---|
| `isa_encoding.py`, `isa.py` | Instruction fields, operands, state updates and launch effects |
| `config.py`, RTL facts | Memory geometry, queues, controller ports and disagreements |
| `sw.py` | Mappings, tensor indices, ABI, address units and completion rules |
| `nums.py` | Packing, reduction, rounding, scales, clipping and readout |
| `app.py` | Workload contracts and observable outputs |
| `kernels/`, `provenance/` | Expert origins, revisions and license records |

Use the [spec](../examples/designs/gemmini/spec/) or an exported
`command-binding.json`. A command that starts a controller establishes a
launch. Its internal transfers need [controller evidence](cca-schedule.md#inspect-a-hardware-loop).
Unresolved effects stay visible. The publication format selects the shared
[word image](../src/merlin/tools/cca/word_image.py) or
[block object](../src/merlin/tools/cca/block_object.py) reader.

<details>
<summary>Check expert sources and target independence</summary>

Point each checkout variable at a local repository containing the pinned
objects. Merlin verifies licensing and hashes the inputs. Count source files,
assembled programs and complete lifts separately.

```sh
merlin cca experts examples/designs/atlas/kernels/baremetal.json \
  --checkout "$ATLAS_NPU" --out out/experts/atlas
merlin cca experts examples/designs/mx_gemmini/kernels/micro-mx.json \
  --checkout "$NPU_EXPLORATION" --out out/experts/mx
python -m pytest -q tests/unit/test_no_target_names.py tests/unit/tools/cca/test_stage_boundary.py
```

`merlin cca lift --shared-only` uses ISA effects without compiler artifact
bindings. [Shared analysis tests](../tests/integration/tools/cca/test_shared_analysis.py)
exercise register histories and code/scale dependencies without publication
readers. A new effect needs a positive example, a missing optimization and a
rejected trace. Name checks alone cannot establish portability.

</details>

## Compare before and after emission

Consider a signed INT8 product with M = 16, K = N = 2048 and INT32 output.
The ABI buffers contain 16 × 2048, 2048 × 2048 and 4 × 16 × 2048 bytes.
Use the retained case containing `forward.elf` and `compile/`. Set `commands`
to its final commands MLIR, `facts` to matching RTL facts, `bank` to the
verified expert catalog and `work` to a fresh directory.

```sh
target=examples/designs/gemmini/spec
merlin cca query --expert-catalog "$bank" --expert-id paper --facet dependencies --limit 2
merlin cca lift --elf "$case_dir/forward.elf" --entry gemmini_device_0 \
  --target "$target" --facts "$facts" --compile-dir "$case_dir/compile" \
  --buffer a0=lhs:32768 --buffer a1=rhs:4194304 --buffer a2=output:131072 \
  --max-events 100000 --out "$work/lift"
merlin cca analyze "$work/lift" --expert-catalog "$bank" --expert-id paper \
  --out "$work/comparison"
merlin cca schedule --commands "$commands" --emitted "$work/lift" \
  --entry gemmini_device_0 --target "$target" --facts "$facts" \
  --expert-catalog "$bank" --expert-id paper --out "$work/checked-plan"
```

The compiler and expert can visit the same products in different orders.
In the Figure 10 replay, the compiler visited 32 N panels × 128 K steps × 4
inner N tiles. The expert used 16 × 128 × 8. Both issued 16,384 products.
Their operands and traffic explain more than the product count alone.

## What an observation means

Start with `analysis.json`. Follow a witness's event IDs into `lifted.json`.
`cca.mlir` exposes the analysis as IR. `opportunities.json` links a finding
to its JSON pointer, citation, eligible rewrites and checks.

| Observation | Evidence | Limit |
|---|---|---|
| `local_dependencies` | A local write reaches a resolved read | Unknown intervening effects break the chain |
| `replicated_bodies` | Repeating groups of distinct PCs in a complete loop | Several source transformations can yield that pattern |
| `alternating_buffers` | A/B/A/B transfers, disjoint slots and interleaved consumers | Timing must establish actual overlap |
| `lifetimes` | First write through last resolved read per row version | Physical reservations can last longer |
| `load_windows` | Row bands, transitions, run lengths and distance to first read | Bank service and stalls need independent evidence |
| `block_scaled.witnesses` | Codes and scales each reach their consumers | Unknown writes or missing completion invalidate reuse |

The [inverse analysis](../src/merlin/tools/cca/inverse.py) can recover
coordinates for a zero-seeded stationary RHS product. It checks tails,
accumulator continuation and final stores. Check numerical equivalence
separately. For an executed path, require a complete oracle match.

```sh
merlin cca oracle --elf "$elf" --trace "$commits" --target "$target" --facts "$facts" \
  --entry main --follow-trace --require-exact --out "$work/oracle"
```

This requires a completed path, at least one command and known words and
operands at every matched PC. Record trace-supplied decisions. Unvisited
branches remain unverified.

<details>
<summary>Bind a workload and its retained stages</summary>

An expert entry pins a relative `analysis` path, `analysis_sha256`,
`program_sha256`, `scope` and optional `contract`. Pass `--contract FILE`
to `cca analyze` when preparing an expert. A declaration cannot override a
conflicting compiler contract. The [validator](../src/merlin/tools/cca/workloads.py)
checks shapes, dtypes, packing, access, seed and readout.

- Matrix products use MK, KN and MN tensors. Convolutions use NHWC, HWCF and
  NHWF with strides, dilations and top, left, bottom, right padding.
- A grouped exit for 35 columns at scales 1, 0.5 and 0.25 uses
  `{"group_columns":16,"scale_bits":[1065353216,1056964608,1048576000],"relu":true}`.
  The final scale covers three columns. Store tiles must respect groups.
- Block-scaled products keep codes and scales distinct. A logical 64 × 2
  scale matrix stored as 2 × 64 uses `{"order":[1,0],"tile":[1,1]}`.
  Connected edges must agree on tensor name, dtype and packing.
  For these declarations pass `--contract-spec examples/designs/mx_gemmini/spec`
  to `cca analyze` or `cca query`. The selected spec and binding must match
  the evidence. Use the schedule's `numerics.spec_policy_sha256` (the canonical
  digest of the entire numerical view) for `policy_sha256`. This checks the
  declared interface only. It establishes no execution or numerical agreement.

```sh
merlin cca stages --phase "$work/comparison" --lift "$work/lift/lifted.json" \
  --compile-dir "$case_dir/compile" --binary "$case_dir/forward.elf" \
  --program-dir "$program_dir" --lower-dir "$lower_dir" --out "$work/stages.json"
```

A matched digest establishes identity with an earlier record.
`inventory_only` means the file was hashed during inspection.

</details>

## What changed in the binary?

In one local Figure 10 replay, three schedules used the same signed inputs,
goldens and cold-call harness. All passed with 128 stores and two fences.

| Ordered changes | LHS requests | RHS requests | KiB before compute | Annotated Spike cycles | gSIM cycles |
|---|---:|---:|---:|---:|---:|
| Widen loads | 1,024 | 4,096 | 160 | 921,061 | 1,009,188 |
| Reuse operands before widening | 32 | 4,096 | 160 | 852,457 | 939,323 |
| Then overlap loads | 32 | 4,096 | 33 | 630,669 | 728,562 |

Reuse removed 992 LHS requests. Overlap changed when requests issued while
keeping both request counts fixed. Both engines ranked these three schedules
the same way. This single shape does not qualify the model across workloads.
[Retained-pair checks](../tests/integration/tools/cca/test_qualification.py)

<details>
<summary>Rebuild the three Figure 10 candidates</summary>

Use a prepared one-case public dense panel in `$panel`, a fresh absolute
`$work` directory, and pinned Annotated Spike and gSIM builds.

```bash
set -eu
export MERLIN_DENSE_PANEL_BUNDLE="$(realpath "$panel/bundle")"
python - "${work:?set work to a fresh directory}" <<'PY'
import json
import sys
from pathlib import Path
from merlin.oot.repository import scaffold

for variant, passes in {
    "wide": ["widen_loads"],
    "retain": ["reuse_operands", "widen_loads"],
    "overlap": ["reuse_operands", "widen_loads", "overlap_loads"],
}.items():
    root = Path(sys.argv[1]) / variant / "oot"
    scaffold.create(root, target="gemmini", flavor="xdsl", levels=["commands", "isa"],
                    design=Path("examples/designs/gemmini/spec"), input="merlin.placed")
    pipeline = {"schema": "merlin.oot.pipeline", "passes": [
        {"name": name.replace("_", "-"), "after": "commands", "library": "dense." + name}
        for name in passes
    ]}
    (root / "dialect/transforms/pipeline.json").write_text(json.dumps(pipeline))
PY
for variant in wide retain overlap
do
    path="$work/$variant"
    python -m merlin.oot grade-panel "$path/oot" --kind dense --panel "$panel/panel.json" \
        --fidelity cycle-approx --timeout 180 --verify-command-schedule --word-poison \
        --keep-artifacts --out "$path/grade" --verdict > "$path/grade.json"
    elf="$path/grade/candidate/000/forward.elf"
    digest=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["artifacts"][0]["sha256"])' "$path/grade.json")
    merlin runtime run-elf "$elf" --target gemmini --engine gsim --sha256 "$digest" \
        --timeout 600 --out "$path/rtl"
done
```


Each rebuild needs its own grade and timing receipts. Use the exact published
ELF digest for the RTL replay.

</details>

<details>
<summary>When equal traffic hides a placement change</summary>

On a warm 1 × 2048 × 113 product, two schedules each sent 256 RHS requests
to each of two bands. Median distance to first read was 12 commands. Changing
placement increased switches from 3 to 255 and reduced the longest run from
128 to 2. Measured gSIM cycles fell from 36,596 to 29,896. Recheck on new
shapes before selecting a rule.

`dense.overlap_loads` changes issue order. `dense.stage_weights` moves K
slices across banks while preserving order. For a single M tile, append
this entry after widening and load ordering in `dialect/transforms/pipeline.json`.

```json
{"name":"stage-weights","after":"commands","library":"dense.stage_weights"}
```

The mapping must expose an even bank count of at least four, two free banks
and uniform slot pitch. Inspect the check with
`merlin cca contracts --entry dense.stage_weights`.
[Weight staging tests](../tests/unit/compiler/target/test_weight_staging.py)

</details>

## Check what the agent used

The [expert pilot](../examples/experiments/pilots/cca-on-vs-off.yaml) gives
both authors the same frozen compiler. Only the treatment can query the
catalog. The full EL3 and EL4 studies start fresh. Both use scheduling and
transformations. EL4 adds expert access.

Keep three records separate. A tool grant establishes access. A successful
broker call records an observation. A verified change requires a new grade
and a check of the emitted mechanism. Even a matching change cannot establish
why an author chose it.

<details>
<summary>Qualify a broker citation</summary>

Use passing public grades with retained artifacts, executed schedule checks,
the same capture and timing window, and one counted dense invocation.
The evaluator re-lifts both binaries and checks the selected pass, surrounding
pipeline and per-buffer coverage.

```sh
merlin cca qualify "$analysis" --broker-log "$log" --citation "$citation" \
  --candidate "$cited_lift" --target "$target" --facts "$facts" \
  --before "$before" --before-grade "$before_grade" --before-rtl "$before_rtl" \
  --after "$after" --after-grade "$after_grade" --after-rtl "$after_rtl" \
  --out "$work/qualification"
```

Inspect `mechanism.verified_change` and `command_pipeline.isolated_command_insertion`
separately from the cycle delta. Removing the cited pass must recover the
baseline sequence for an isolated insertion. A negative delta means fewer
cycles. Omit both RTL receipts for modeled evidence alone.

For a retained public grade, inspect a proposal directly.

```sh
merlin cca advise --grade "$grade" --target "$target" --facts "$facts" \
  --expert-catalog "$bank" --expert-id paper --out "$work/advice"
```

A different expert workload supports a hypothesis. Per-tensor deltas need
matching contracts. Use `--observations-only` to skip pass decisions.

</details>

<details>
<summary>Automatic reviews and follow-up</summary>

Study configurations explicitly select feedback. A direct compiler run can request an
automatic brief when CCA has one bound expert, target and facts, at least
checks feedback, and a retained public dense or direct-convolution objective.
An explicit `feedback: []` disables automatic selection.

The [review loop](../src/merlin/agent/nodes/steps/cca.py) starts from expensive
public cases. It skips unchanged schedules, counts failed attempts and checks
a soft 45-second limit between calls. It allows three diagnoses. No final
tier supplies feedback. Read `broker/cca-advice` for the linked ELF,
citation and text sent to the author.

```sh
merlin cca qualify-review --session "$session" --round 0 --proposal dense.stage_weights \
  --before-grade "$initial_verdict" --after-grade "$candidate_verdict" \
  --target "$target" --facts "$facts" --expert-catalog "$bank" \
  --out "$work/qualification"
```

This requires a distinct ELF, the proposed command IR and the decoded effect.
For an alternative implementation, use `merlin cca reconcile` with the
original brief and citation.

</details>

## Recheck a publication

Use trusted evaluator inputs in fresh directories. Preserve the original
publications and their source, simulator and harness identities.

| Path | Check | Limit |
|---|---|---|
| [Mixed Gemmini](../tests/integration/tools/cca/test_gemmini_mixed.py) | Bind placed calls to device symbols, ordered operands and rolling storage | A lexical site may run zero or many times |
| [Atlas image](../tests/integration/tools/cca/test_atlas_native.py) | Recheck image, delay slots, DMA order and full DRAM contents | Intersecting DMA and compute intervals do not measure speedup |
| [Connected MX](../tests/integration/tools/cca/test_mx_connected.py) | Check code and scale addresses, outputs and register reachability | A port trace without an ELF digest cannot qualify timing |

<details>
<summary>Replay paired builds</summary>

The rolling command relinks a trusted harness containing `interface.mlir`,
`capture.S`, `capture.bin`, `harness.c`, `rolling` and `rolling_grouped`.
Raw outputs or biased unit-scale narrowing without ReLU have separate
readout checks. Atlas requires its trusted local emitter and retained Penguin
runs. MX requires reload and resident variants of one connected publication.

```sh
merlin cca rolling --root "$forward" --target examples/designs/gemmini/spec \
  --facts "$MERLIN_GEMMINI_FACTS" --out "$work/rolling"
merlin cca image-dma --target examples/designs/atlas/spec --facts "$MERLIN_ATLAS_FACTS" \
  --before "$MERLIN_ATLAS_CONNECTED/width-64-mandatory" --after "$MERLIN_ATLAS_CONNECTED/width-64-optimized" \
  --emitter "$ATLAS_EMIT" --out "$work/atlas"
merlin cca scale-residency --target examples/designs/mx_gemmini/spec --facts "$MERLIN_GEMMINI_MX_FACTS" \
  --publication "$MERLIN_MX_CONNECTED/narrow" --before "$MERLIN_MX_PAIR/reload" --after "$MERLIN_MX_PAIR/resident" \
  --before-trace "$reload_digest" --after-trace "$resident_digest" --out "$work/mx"
```

</details>

<details>
<summary>Rebuild evidence after a design change</summary>

Use trusted fixtures in a separate evaluation environment. Keep sibling
backends and original captures outside author sandboxes.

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

</details>
