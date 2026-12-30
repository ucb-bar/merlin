# Inventory the bundled designs

After this page you can list what each instruction form of a bundled design declares and what backs it.

Run the commands from the repository root with the `spec` extra installed. The first reads source without importing it, the second executes the bundled designs, the third writes the inventory.

```sh
merlin design lint examples/designs --all
merlin design lint examples/designs --all --python --effects
python -m merlin.testgen.qualification.inventory examples/designs --qualify > "$OUT/inventory.json"
```

Look at one form first:

```sh
$ jq -c '.gemmini.component.forms["MVOUT.mvout"]' "$OUT/inventory.json"
{"availability":"available","compiler_use":"allowed","mappings":["matmul"],
 "register_operands":true,"packet_route":false,"evidence":["equations","numerical_candidates"]}
$ jq -c '.gemmini.component.evidence_counts' "$OUT/inventory.json"
{"equations":11,"issue_effect":2,"numerical_candidates":3,"partial_update":1,"reduction_modes":2,"transition":14}
```

Read `availability` first: a disabled form has an encoding and nothing more. `evidence` names the kinds of statement the design makes about the form. The counts overlap, so never add them into a coverage percentage. **`--qualify`** also replays each case predicate through the encoder and decoder. None of this certifies device execution.

## Designs and systems

Seven bundled designs have all six files. Four directories hold only a `sys.py` and inherit the rest:

```text
RVV ── Saturn ─┬─ Iris      two compute harts and a vector-only hart
               └─ Kodiak    two compute cores and a scalar core
Muon ─ Radiance             replicated issuers and a shared matrix interface
```

The inventory keeps their sources apart: `files` hashes what a directory wrote itself, `inherited_files` what came from its parents, and `component_inputs` what a sibling design contributed.

Next: [Independent checks of the bundled designs](independent-checks-of-the-bundled-designs.md)
