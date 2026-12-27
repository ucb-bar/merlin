# Inspect a schedule before emission

Use CCA to inspect a planned command stream or compare it with a lifted
[expert implementation](cca.md). The compiler can schedule and verify a
program without CCA or an expert.

```text
placed MLIR ──► checked commands ──► ISA ──► binary
                      │                       │
                      ▼                       ▼
                 schedule view ◄─────── independent lift
                      │
                      └── compare with a pinned expert (optional)
```

## Stop before code generation

Set `INPUT` to a placed dense program, `FACTS` to the matching CIRCT facts
directory and `OUT` to a fresh working directory.

```sh
SPEC=examples/designs/gemmini/spec
merlin oot new "$OUT/compiler" --target gemmini --flavor xdsl \
  --levels commands,isa --design "$SPEC" --input merlin.placed
merlin oot compile "$OUT/compiler" "$INPUT" --out "$OUT/inspect" \
  --design "$SPEC" --facts "$FACTS" --through cca
```

This path needs a non-composed xDSL compiler with a shared commands stage
and a named routine per placed product. Select one dense entry with
`--cca-entry`. Add `--cca-expert-catalog "$CATALOG" --cca-expert-id "$ID"`
for comparison. The evaluator opens the catalog after compilation stops.
Use `--no-probes` to omit trial rewrites.

| Starting point | Command | Scope |
|---|---|---|
| Placed program | `merlin cca program --placed "$INPUT" --target "$SPEC" --out "$OUT/placed"` | Dispatch order, values and lexical lifetimes, even without a commands stage |
| Saved commands | `merlin cca schedule --commands "$COMMANDS" --entry "$ENTRY" --target "$SPEC" --facts "$FACTS" --out "$OUT/plan"` | Product traversal, dependencies and resource assignments |
| Full compile | Replace `--through cca` with `--with-cca` and choose a fresh output | Check the schedule, resume from its digest and validate the final build |

## Read the evidence

Look in `$OUT/inspect/cca/` or directly under the standalone command's output.

| File | Inspect |
|---|---|
| `schedule.json` | Routine contract, transfers, products, dependencies and any expert comparison |
| `cca.mlir` | Issues, layouts, coverage, digests and up to eight coordinate witnesses |
| `opportunities.json` | Checked trials, static costs, citations and evidence scope |

Compare logical coordinates before comparing issue order. Two schedules may
cover the same products but load weights in different groups. CCA records
producer loads, resident reuse, partial sums, memories and rows. The digests
cover the selected product stream. Printed witnesses show a sample.

For a direct convolution, read `dispatches[].contract`, `tensor_roles` and
`selected`. A legal native narrowing readout can coexist with a refused
`windows[].rolling_readout`. Each route has its own requirements.
[Convolution test](../tests/integration/tools/cca/test_kernels.py)

For an emission audit, pass `--emitted "$LIFT"` to `merlin cca schedule`.
It checks the compiler-bound lift against the planned schedule, including
product coordinates, dependencies, placement and order. An incomplete path
fails. A different expert traversal is a comparison result.

<details>
<summary>Rebuild and retain a complete compilation</summary>

Use a two-layer INT8 bundle with a program named `forward`, the compiler
created above, matching facts and the configured RV64 toolchain and simulator.

```sh
R="$OUT/compiler"
L="$OUT/lowered/forward"
S="$BUNDLE/programs/forward"
V="$OUT/verified/scheduled"
merlin oot lower "$R" --design "$SPEC" --bundle "$BUNDLE" --keep-stages --out "$OUT/lowered"
merlin oot compile "$R" "$L/interface.mlir" --context "$L/context.json" \
    --design "$SPEC" --facts "$FACTS" --with-cca --out "$OUT/build" \
    --source "$S" --lower "$L" --artifacts "$OUT/inspection"
merlin oot check-interfaces "$R" "$BUNDLE" --program forward \
    --variant scheduled "$L/interface.mlir" --mode rv64 --engine spike-timing \
    --exact-float --design "$SPEC" --out "$OUT/verified"
merlin oot artifacts --build "$V/compile" --source "$S" --lower "$L" \
    --cca "$OUT/build/cca" --elf "$V/forward.elf" --numerical "$OUT/verified/verification.json" \
    --timing "$V/spike-timing.json" --out "$OUT/compilation"
```

The verification harness recompiles the interface and reproduces the
capture's weight permutations. The CCA view must match the verified
placed and command digests. `manifest.json` records SHA-256 and relative
paths for retained files. Use trusted evaluator records. Hashes identify
contents, not authors.

| Stages | Retained artifacts |
|---|---|
| 00–02 | Source, FX, deployed graphs, recipe |
| 03–04 | model2MLIR input and global rewrites |
| 05–06 | Dispatch, placement, host graph and target input |
| 07–08 | Program schedule and command transformations |
| 09–10 | CCA observations and generated ISA |
| 11–12 | Emission, ABI, verification and execution receipts |

For a flat RV64 replay, copy `program.json`, `program.bin`, `abi.json`
and `load-map.json` from `11-emission/` to a new directory. Use
`merlin runtime run-flat "$DIR" --target gemmini --sha256 "$MANIFEST_SHA" --out "$OUT/flat"`.
The loader needs a self-checking program, one RAM region, entry point,
segment bounds, zero-fill ranges and HTIF mailbox addresses. Spike loads
the bytes through `--kernel`. This path checks function only. A device
image uses its declared loader instead.

</details>

## Inspect a hardware loop

A host launch can trigger many device instructions. To see them, use the
same FIRRTL that produced the facts. The design declares module ports,
selector slices and payload wires. Controller replay is separate from the
experiment's permission to emit hardware-controlled instructions.

```sh
"$MERLIN_RISCV64_UNKNOWN_ELF_GCC" -nostdlib -nostartfiles -Wl,-e,kernel \
  tests/fixtures/cca/gemmini/matrix.S -o "$OUT/matrix.elf"
merlin circt controller --module LoopMatmul --entry kernel --target "$SPEC" \
  --facts "$FACTS" --fir "$MERLIN_GEMMINI_FIR" --elf "$OUT/matrix.elf" \
  --out "$OUT/controller" --firtool "$MERLIN_FIRTOOL" --verilator "$MERLIN_VERILATOR"
```

Compare `lifted.json` (host), `output.json` (raw stream), `controller.json`
(storage and decoded commands) and `cca.mlir` (dependencies). Repeat with
`conv.S` and `LoopConv`. The default single-clock harness accepts every
output and supplies no downstream completions. Missing inputs, ambiguous
selectors and failure to drain within `--cycles` invalidate the run.

For [long.S](../tests/fixtures/cca/gemmini/long.S), try `--service-period 4`.
Each service tick returns at most one completion per nonempty queue.
With `--ready-period 2`, the receiver accepts alternate ticks. Equal
`stream.multiset_sha256` with unequal `stream.order_sha256` means the same
commands arrived in a different order. These ticks describe the harness.
[Independent controller fixture](../tests/fixtures/cca/walker.fir)

## Compare measured changes

Static costs prioritize trials. Fewer loads can still mean more scalar work.
Screen two retained public grades from the same workload and timing domain.

```sh
merlin cca screen-panel --before "$BEFORE" --after "$AFTER" --target "$SPEC" \
  --transformation dense.stage_weights --facts "$FACTS" --out "$OUT/modeled.json"
merlin cca screen-panel --before "$BEFORE" --after "$AFTER" --target "$SPEC" \
  --transformation dense.stage_weights --rtl-index "$INDEX" --out "$OUT/checked.json"
```

The RTL index maps each case to a pair such as
`{"before":"a/elf-replay.json","after":"b/elf-replay.json"}`. Use one
pinned RTL build. Both modeled runs count toward evaluation cost. A trial
requires changed commands and a shorter modeled call. Skipped cases contribute
a ratio of one to the screened geometric mean. Check RTL on skipped cases too.

<details>
<summary>When can a static estimate justify a trial?</summary>

Generate independent training and validation panels with `--facts`. Each
needs at least five distinct changed shapes. Keep the design, transformation,
checker, engine and timing window fixed. Unchanged command IR supplies controls.

```sh
merlin cca calibrate --train "$TRAIN" --validate "$VALIDATE" --out "$OUT/model.json"
merlin cca schedule --commands "$COMMANDS" --entry "$ENTRY" --target "$SPEC" \
  --facts "$FACTS" --calibration "$OUT/model.json" --out "$OUT/new-shape"
```

The [estimator](../src/merlin/tools/cca/calibration.py) uses median log speedup
among five neighbors. Its margin is the largest leave-one-out training error.
Validation must beat a no-change prediction in mean absolute log error and
select at least three trials with no ties or losses. Use `--rtl` only with
paired RTL receipts for both splits.

Read `probes[].static_forecast` in `opportunities.json`. A trial requires an
eligible rewrite, matching sources, an unseen shape, in-range features and
gain above the margin. Timing remains unmeasured until execution.

</details>
