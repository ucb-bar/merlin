# Choose among instruction matches

After this page you can read the ways the **matched instructions** cover a program, and pass your choice on.

Matches overlap: one instruction may cover two operations that two others could cover separately. The `extraction` section of a match report lists every cover that supplies the results the program returns.

## The frontier

Each cover has three costs: dispatches, bytes crossing between host and device, and local storage reserved. The [fork and join test](../../tests/unit/compiler/test_indexed_extraction.py) covers a diamond of four vector operations, `a = ReLU(x)`, `b = a`, `c = a - y`, `d = b + c`:

```python
    costs = [p["cost"] for p in result["frontier"]]
    assert {(c["dispatches"], c["boundary_bytes"], c["reserved_bytes"]["local"]) for c in costs} == {
        (1, 12, 20), (2, 28, 16), (3, 36, 12)}
```

Boundary bytes count each input or output of a group once per storage. Reserved bytes are the largest occupied offset per storage. One dispatch moves the fewest bytes and needs the most storage. Three dispatches do the opposite. No row beats another on every count, so the frontier keeps all three. These are counts, not measured speed.

## Hand a choice to CCA

Every plan has an `id` that binds the design, the equations and the ordered groups. Once your compiler has chosen one:

```python
from merlin.tools.cca.equations import plan_declarations

rows = plan_declarations(design, report, selected_id)   # selected_id from extraction.frontier
```

Pass `rows` as `compiler.math_matches` when you lift a binary with [CCA](../09-common-compute-abstraction/README.md).

## Replay a measured pair

When an evaluator has archived two builds with their measurements, recheck the pair without running candidate code:

```sh
merlin design qualify-dispatch "$spec" "$measurement" --out "$out/replay.json"
```

The directory holds a baseline and a candidate build of each program with their receipts. For each side Merlin checks the receipt against the measurement identity and the workload, recomputes the binding proofs from the saved compile directory and reads the counters. Both sides must share harness, inputs and toolchain, and the **timing model** must be pinned. A case ends as `paired` with a cycle ratio, `identical_binary` or `refused` with a reason, and any refusal makes the command exit nonzero. No candidate code runs. The ratio compares two archived compilers. It does not show that one extracted plan caused the difference.

Next: [Limits of indexed equation matching](limits-of-indexed-equation-matching.md)
