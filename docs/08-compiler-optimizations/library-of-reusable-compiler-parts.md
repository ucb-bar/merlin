# Library of reusable compiler parts

The library holds reusable compiler parts: optimization guidance in `lib/prompts/` and transformations in `lib/transformations/`. After this page you can ask which parts apply to a design and read a catalog entry.

## Ask what a design admits

Each part states the hardware traits it requires. A trait is one property of a design, such as a **scratchpad** or explicit DMA, and Merlin derives it from the [design](../01-describe-a-design/README.md), never from its name:

```console
$ merlin lib transforms examples/designs/gemmini/spec
"traits": {"design": "gemmini",
  "present": ["accumulator", "banked", "explicit_dma", "hardware_hazards", "int8_int32acc",
              "queued_dependency", "rocc", "scratchpad", "systolic", "weight_stationary"],
  "evidence": {"accumulator": "software.mappings.matmul.result_storage", ...}}
```

`evidence` cites the declaration behind each trait. The rest of the output lists the passes a [plan](../05-lower-a-program/steer-lowering-with-a-plan.md) can select and the catalog entries that apply. A refusal names what is missing. On the Atlas example design, the family `systolic` reports:

```json
{"requires": ["systolic", "scratchpad", "accumulator", "explicit_dma"], "eligible": false,
 "missing_traits": ["accumulator"], "refusal": "requires accumulator, which atlas does not have"}
```

A trait the declarations do not determine is reported as unknown. `merlin lib prompts SPEC --out DIR` copies the guidance that applies to a design.

## The catalog

The [catalog](../../lib/transformations/catalog.json) binds each pass id to a function, a checker, a test and its conditions. The entry `dense.widen_loads`, shortened:

```json
{"id": "dense.widen_loads", "family": "systolic", "level": "commands",
 "requires": ["explicit_dma"], "needs": ["transfers.*.load.max_row_bytes"],
 "call": "merlin.compiler.target.systolic.dense.passes:widen_loads",
 "contract": {"precondition": "Joined transfers cover adjacent tiles with compatible strides and limits",
              "expected_effect": "fewer requests for equal bytes"}}
```

`requires` lists traits and `needs` the facts of the design that the pass reads, so the pass holds no hardware number of its own. `contract` says when the pass is legal and what it should change. The checkers of some entries are proved in Lean for every input: [Lean proofs](../../src/merlin/verification/proofs/README.md) lists the theorems and what they assume.

A compiler author in a study is offered only the entries with a **`transfer`** test, which runs the pass unchanged on more than one design. `merlin.library.offered()` returns them.

## Scheduling and pass selection

Passes of a plan run in plan order, before placement. An OOT compiler selects a pass by its id and runs it at the level the pass declares ([add a target pass](../07-out-of-tree-compilers/add-an-oot-compiler-pass.md)). [Notebook 06](../../examples/tutorials/06-transformations-lib.ipynb) applies passes step by step. When you add a pass, run the [layout tests](../../tests/unit/compiler/test_library_layout.py).

Next: [Model of device storage and instructions](model-of-device-storage-and-instructions.md)
