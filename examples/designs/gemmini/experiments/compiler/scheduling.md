# Gemmini scheduling experiments

Keep expert kernels and CCA outside these comparisons. Use the same compiler
input, Gemmini spec and RTL facts in every arm. Measure functionality on Spike,
cycles on Annotated Spike, and spot-check the command protocol on Verilator.

| Experiment | Vary | Hold fixed | Record |
|---|---|---|---|
| Issue order | Drain between current computation and future loads, or issue them in one checked epoch | Placed program, inputs, golden, host graph, block geometry, all data command operands, ABI, runners | Exact results, executed command words, drain count, relevant busy cycles and full counter window |
| Automatic selection | Streaming baseline or a measured two-window rule frozen after two training shapes | Compiler, runner, mapping, arithmetic and all paired inputs | Confirmation samples, held-out cycles and exact fallback for changed geometry, missing facts or an expired compiler identity |
| Mixed program | Apply checked scheduling to the second dispatch | Both original contractions, saturation on the host, two returned tensors, exact input bytes | Identical host graph, exact outputs, complete paired counters or the model's reason for refusing an estimate |
| Agent authoring | EL3 tool grants, with or without the scheduling broker | A single qualified functional seed, shared transformations, public witnesses, replay budget, Codex and CPU budget | Time to first exact candidate, time to first exact 10% cycle reduction, invalid compiler trials, successful schedule application checks, final exactness and timing |

## Reproduce the compiler experiments

Run from the Merlin checkout with the usual RV64, LLVM and simulator setup.
`MERLIN_RTL_FACTS` points to the verified Gemmini facts consumed by the backend.
The issue-order comparison derives its three source geometries from the spec's
primitive tile size. Its 2 × 1 × 2 blocking is the shared experiment control.
These destinations are the ones Notebook 05 reads.

```sh
export PYTHONPATH=../gemmini-mlir
schedule_out=out/development/optimization-tools/current-command-schedules-v3
python ../gemmini-mlir/tests/integration/dense_panels.py \
  --compare-issue-order --engines spike spike-timing verilator \
  --design examples/designs/gemmini/spec --facts "$MERLIN_RTL_FACTS" \
  --out "$schedule_out/paired-rtl"
python ../gemmini-mlir/tests/integration/dense_panels.py \
  --qualify-policy --design examples/designs/gemmini/spec \
  --facts "$MERLIN_RTL_FACTS" --out "$schedule_out/qualified-current"
python ../gemmini-mlir/tests/integration/dense_panels.py \
  --engines spike spike-timing verilator \
  --design examples/designs/gemmini/spec --facts "$MERLIN_RTL_FACTS" \
  --out "$schedule_out/automatic"
python ../gemmini-mlir/tests/integration/dense_panels.py \
  --check-mixed-schedule --design examples/designs/gemmini/spec \
  --facts "$MERLIN_RTL_FACTS" --out "$schedule_out/mixed"
python ../gemmini-mlir/tests/integration/shared_panels.py \
  --row-join --design examples/designs/gemmini/spec \
  --facts "$MERLIN_RTL_FACTS" --out "$schedule_out/shared-verified"
```

For a new placed source, have the target backend construct the plan from the
current source and platform. Verify the binding, compile the plan, then check
the applied decision and emitted command SCF. Add `--schedule-dispatch INDEX`
when selecting one site in a program with multiple dispatches.

```sh
design=examples/designs/gemmini/spec
python -m conversion.input_to_matrix.mixed "$placed" --design "$design" \
  --facts "$MERLIN_RTL_FACTS" --dense-panel-block 2 1 2 --write-schedule --out "$proposal"
merlin schedule verify "$proposal" --source "$placed"
python -m conversion.input_to_matrix.mixed "$placed" --design "$design" \
  --facts "$MERLIN_RTL_FACTS" --dense-schedule "$proposal" --out "$compiled"
merlin schedule applied "$proposal" --receipt "$compiled/command-scf-lowering.json"
merlin schedule commands "$compiled/command-scf-lowering.json" --receipt \
  --stream-out "$compiled/command-operands.json"
```

`schedule applied` checks the decision, SCF materialization and artifact
hashes. The separate functional runner checks the actual instructions and
operands using the target ISA packer and compares outputs with the independent
host reference. A proposal has no portability guarantee across source or
target changes. Production compiler rules construct a new proposal for each
eligible dispatch and retain the verified fallback.

## Compare agent authoring

The [Figure 10 follow-up](../../../../experiments/gemmini-scheduling.yaml)
is the standalone authoring comparison. It prepares the PyTorch cases and a
common single-output-tile compiler directly from the YAML. See the
[experiment instructions](../../../../experiments/README.md) to prepare and plan it.
The procedure below describes the earlier integration pilot and its artifacts.

Generate a common seed with `merlin oot new "$seed" --target gemmini
--flavor xdsl --levels commands,isa --input merlin.placed --design
examples/designs/gemmini/spec --split-pipeline`. Start with its empty target
pass list. The shared compiler derives blocking and makes the schedule
available as SCF. A pipeline can then declare a reusable rewrite.

```json
{
  "schema": "merlin.oot.pipeline",
  "passes": [
    {"name": "widen-loads", "after": "commands", "library": "dense.widen_loads"}
  ]
}
```

The generated compiler writes the IR before and after each pass. Use
`merlin schedule products "$after" --before "$before" --design
examples/designs/gemmini/spec` to replay the two stages against the same
design. To match that checked stage to the executed instructions and
register operands, run the dense native grader with
`--fidelity cycle-approx --verify-command-schedule`. It retains the
execution check alongside the compile receipt.
To use a frozen OOT pipeline inside the maintained Gemmini mixed compiler,
pass `--command-pipeline "$oot"` when compiling placed MLIR. This runs the
same command passes on eligible raw products and uses the normal backend
paths for the remaining dispatches.

Use the [EL3 scheduling study](schedule-shared-projections.yaml) with a qualified
functional continuation and its prepared input receipts. Balance both arms
for every repeat. Its performance stage grades shared projections. The
[convolution study](schedule-convolution.yaml) changes the performance stage
and case. The [smoke study](schedule-smoke.yaml) uses two shared-projection
cases to exercise the EL4 scheduling and lowering brokers. For the dense
schedule authoring loop use the
[dense authoring study](dense-scheduling.yaml), with three matched
repeats and a 30-minute authoring limit per arm. Both dense arms can import
the shared scheduling implementation through the optimized compiler profile.
The scheduling broker grant is the variable under test. Both arms use a
generated `commands,isa` seed. The six development captures and six held-out
captures cover aligned products, tails, narrow decode and a longer
reduction. The final tier opens the held-out panel after authoring.

```sh
study=examples/designs/gemmini/experiments/compiler/dense-scheduling.yaml
merlin agent study "$study" --plan --prepared-inputs "$prep" \
  --continue-from "$seed_run" "$seed_commit"
```

For a new run, pass the prepared inputs named in the YAML to
`merlin agent prepare "$study" --out "$prep_dir"` using the environment or
`--input NAME=PATH`. Then set `prep="$prep_dir/prep.json"`. The
[original JSON study](study-el3-dense-scheduling.json) remains the configuration
record for earlier runs. Each receipt pins the configuration and task it checked.

Promote only candidates that pass functionality and device admission and
compile their held-out inputs without per-case choices. Count time to the
10% threshold at grading completion, including failed edits and all check
latency. Report sessions that never reach it, tool calls that only inspect IR,
and successful `schedule_applied` checks separately. Freeze each promoted
compiler before evaluating held-out M/K/N changes, live host consumers and
changed storage or completion capabilities. A full-model timing claim needs
the same frozen compiler and complete runs on both arms.
