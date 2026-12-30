# Lean proofs

Some checkers and passes of Merlin are proved correct in Lean, for every input. A proof sits beside the Python it is about and has the same name: `configuration.lean` is next to `configuration.py`. This folder holds only what the proofs share.

| File | Purpose |
|---|---|
| `__init__.py`, `__main__.py` | The gate that checks the theorems |
| `theorems.json` | The list of theorems with their exact statements |
| `lean-toolchain` | The Lean version |
| `model.lean` | Runs the Lean version of the passes, so tests can compare it with the Python |
| `judge.lean` | A program that grading runs. It reads two sets of values and says which are proved equal |

The Lake project is generated in `out/build/proofs` on each machine and is never committed.

## The gate

```sh
python -m merlin.verification.proofs            # check
python -m merlin.verification.proofs --accept   # record the current statements
```

A listed theorem passes when it exists, says exactly what `theorems.json` records and rests only on the core axioms of Lean. `--accept` records changed statements, so review them in the diff. The gate does not notice a changed definition behind an unchanged statement. Review changes to `semantics.lean` and `ir.lean` as well.

## Where each proof is

Paths are relative to `src/merlin/` unless they start with `lib/`.

| Lean | Python it follows | Page |
|---|---|---|
| `compiler/schedule/commands/ir.lean` | `ir.py`: `CommandSchedule`, command operands, structural checks and serialization | |
| `compiler/schedule/commands/semantics.lean` | None. It defines what a kernel does to a configuration state | [Semantics of command kernels](semantics-of-command-kernels.md) |
| `compiler/schedule/commands/kernel_json.lean` | `kernel_json.py`: kernels and effects as JSON, for the comparison tests | |
| `compiler/schedule/commands/primitives.lean` | `primitives.py`: the `hoist_config` rewrite | [Configuration hoist primitive](configuration-hoist-primitive.md) |
| `lib/transformations/target/common/loops/configuration.lean` | `configuration.py`: the pass and its two checkers | [Configuration elimination theorems](configuration-elimination-theorems.md) |
| `lib/transformations/target/common/loops/configuration_loops.lean` | `configuration_loops.py`: the hoist and its checker | [Loop configuration hoist theorems](loop-configuration-hoist-theorems.md) |
| `lib/transformations/target/common/movement/rows.lean` | `rows.py`: `row_problem`, the rule `check_rows` applies to every transfer | [Row rule for transfers](row-rule-for-transfers.md) |
| `verification/reorder.lean` | `reorder.py`: `check_reordering` and `check_rewrite` | [Reordering and product rules](reordering-and-product-rules.md) |
| `verification/products.lean` | `products.py`: `check_product` | [Reordering and product rules](reordering-and-product-rules.md) |
| `verification/whole_program.lean`, `whole_program_proof.lean` | `whole_program.py`, which only writes the input of the judge | [Whole program judge](whole-program-judge.md) |

## Trusted

- The kernel of Lean and the core axioms `propext`, `Classical.choice` and `Quot.sound`. The proofs use no `sorry`, `admit`, new `axiom`, `native_decide` or `bv_decide`.
- The [semantics](semantics-of-command-kernels.md#what-the-model-takes-for-granted): that the declared effects of an adapter are true of the hardware.
- That the Lean model is the Python pass. This is tested, not proved: [Differences between Lean and Python](differences-between-lean-and-python.md).
