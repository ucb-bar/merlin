# Shared design descriptions

Gemmini's authored Python files in `examples/designs/gemmini/spec/` build its compiler contract using Merlin and the Python standard library. Give that directory directly to Merlin. Atlas and MX-Gemmini retain compiler views in `spec/public/`. The declarations below describe the flat format used by portable exports and custom designs. Merlin reads those files as data.

| File | Public declaration | Responsibility |
| --- | --- | --- |
| `config.py` | `CONFIG` | Selected parameters, named constants, derived geometry and parameter domains |
| `sw.py` | `SOFTWARE` | Memories, operation mappings, instruction controls and programming model, using the selected configuration |
| `nums.py` | `NUMERICS` | Formats, scalar arithmetic, reduction rules and numerical policy |
| `isa.py` | `ISA` | Ordered instruction encodings, source-register payloads and operand constraints |
| `app.py` | `APPLICATION` | Required cases, workload stages and output acceptance |

An `ISA` instruction row may also carry `compiler_use`: `{'policy': 'forbidden' | 'allowed', 'reason': ...}`, whether the design's compilers (Merlin's backend and an agent's compiler) may emit that instruction. A row without it is allowed. A forbidden instruction stays in the ISA, so tools still decode, generate and recognize it; Merlin's compiler refuses it, the agent experiments grade it, and every refusal cites `isa.<id>.compiler_use` (`merlin.contracts.isa.policy`). Gemmini forbids its hardware loops, `LOOP_WS` and `LOOP_CONV_WS` with their configuration commands. MX-Gemmini marks the same loops, and its MX-only loop configuration commands, `allowed`: its projection is a native loop. `merlin design machine` keeps every instruction as an op and carries the policy: each operation of `machine.json` repeats its instruction's `compiler_use`, and a forbidden op's TableGen summary and xDSL docstring say so. The policy is part of the ISA view that `isa_sha256` hashes, so changing it makes generated dialects stale. The field is Merlin's annotation, not a hardware fact, so the SpecIR agreement checks (`tests/integration/contracts/check_source.py`, `check_shared.py`) leave it out of the compared and SpecIR-read records.

Address units carry byte sizes. Gemmini local rows contain 16 operand bytes or 64 accumulator bytes. Atlas VMEM operands use four-byte words, while vector storage also has a 32-byte line view. These units are explicit in `SOFTWARE.address_spaces`; consumers must not treat an encoded row, word or line address as a byte address.

`SOFTWARE.storage_resources` optionally declares physical storage controlled by hardware, such as MX-Gemmini's scale memory. Each record gives `bytes`, `banks`, `row_bytes`, and the exact `rtl_fact` identifier in the CIRCT extraction. When RTL is supplied, Merlin requires the named storage fact and compares capacity, bank count, row width and bank depth. The schedule machine records the comparison in its provenance. These resources are outside the allocatable memories used for tile placement. Logical windows, banking conflicts and timing require their own checks.

The enclosing schema is `merlin.design`. Each view carries its own schema (`merlin.design.sw`, `merlin.design.nums`, `merlin.design.isa`, `merlin.design.app`, and `merlin.design.config` for `config.py`) and the same target identity. `merlin.contracts.Design.validate()` checks the cross-references, instruction fields, controls, memory geometry, numerical signatures and test mappings. This is description validation, not a proof of correspondence with RTL.

## Authoring

The files can contain a docstring, assignments, lists, dictionaries, bounded integer arithmetic and imports between the views and `config.py`. Integer `min`, `max`, `bit_length`, scalar comparisons and conditional constants are also interpreted as data. Configuration assertions check boolean expressions without executing Python statements. The only other permitted imports are the public constructors `signed`, `unsigned`, `floating`, `scalar` and `fields` from `merlin.contracts`. Unsigned formats also describe raw storage words and packed operand bytes without asserting integer arithmetic. A scalar constructor captures a restricted integer expression into a record. It does not execute that expression as Python.

`CONFIG` uses `merlin.design.config`. Its `parameters` dictionary is the selected software configuration, imported directly by `sw.py`. Its `constants` dictionary records named source facts, including derived row counts and address widths. `domains` distinguishes architectural, microarchitectural, derived and fixed parameters. A finite `values` list describes source-supported choices, not a claim that Merlin has qualified every choice. For example, Gemmini declares mesh dimensions 8 and 16, but the shipped instruction layout is the selected 16-lane snapshot.

The ISA contains a fixed `configuration_sha256` over the canonical `constants`, `parameters` and `domains` dictionaries. The reader rejects changed configuration data paired with that old catalog. Selecting a different hardware configuration requires regenerating the instruction fields and checking the resulting description against its source. Recomputing the hash alone is not qualification. The hash must not be calculated dynamically inside `isa.py`, since that would hide stale layouts. Existing four-file descriptions remain readable when they have neither a configuration file nor an ISA configuration binding.

For example, Gemmini's `nums.py` declares the operand and intermediate widths once and captures its MAC equation:

```python
MAC = scalar(
    "mac", [("lhs", 8, True), ("rhs", 8, True), ("partial", 20, True)],
    [20, True], "((partial + lhs * rhs + sign) & mask) - sign",
    constants={"sign": 1 << 19, "mask": (1 << 20) - 1},
)
```

The emitted scalar record has `name`, `arguments`, `result` and `expression`, the same fields consumed by SpecIR's `ScalarFunction`. Binary intermediate expressions wrap to signed i64. Arguments have explicit widths and signedness, and the return is narrowed to its declared type. This first evaluator covers pure scalar integer equations. It supplies no floating-point or arbitrary-function fallback.

`isa.py` uses `fields` for rows of `(name, low bit, width, optional constraints)`. Shared layouts are declared once and referenced by instruction records. Those records retain the operand and payload structure used by SpecIR's native instruction codec. The public codec validates layout, bounds, alignment, selector consistency and decoder priority. It does not evaluate the hardware's command preconditions or completion events.

`load_design(path)` assembles the Gemmini spec shipped with the checkout and parses portable declarations as data. `write_design(design, fresh_path)` exports the public format as a flat directory, including configuration when present. The semantic digest covers all resolved views and configuration data. The file hashes identify the public inputs used by the compiler.

## Bound row reductions

A mapping with `operation = "row_reduction"` declares `axis = -1`, a positive `max_width`, a numerical `reduction`, and the ordered instruction `stages`. Each stage has its arithmetic role, instruction ID and empty controls. The input and output are dense tensors of identical positive static shape. See [the instruction bindings](../examples/designs/atlas/spec/public/sw.py) and [the corresponding arithmetic](../examples/designs/atlas/spec/public/nums.py).

The `staged_bf16` engine takes a BF16 input or rounds an explicitly authorized FP32 input once to nearest even. The `sequence` defines named values from `x`, the BF16 reciprocal width `inv_n`, and literal BF16 words. Row sums use adjacent pairs of FP32 values and round once to BF16 per group. Row maxima compare BF16 values. Both pad each group with the specified word and repeat with the partials until one value remains. Addition and subtraction truncate FP32 to BF16. Multiplication rounds to nearest even. The final vector must be finite.

The reference checks a SHA-256 digest for each unary table. Pass the table bytes by role in `numerical_tables` to the compiler pipeline or in `tables` to the tile evaluator. Each table contains 65,536 little-endian BF16 words indexed by input bits. Missing tables refuse execution.

## Inspect and generate a test

```sh
merlin design inspect examples/designs/gemmini/spec
merlin design generate examples/designs/gemmini/spec \
  --case three_panels --out out/scratch/design-tests/gemmini/three-panels
```

The standalone entry `python -m merlin.contracts` accepts the same subcommands without loading the other Merlin tools.

The Gemmini example multiplies `16x48` and `48x16` signed-byte matrices. Its mapping selects 16-element reduction panels. The reference evaluates the declared 20-bit MAC and 32-bit accumulator equations. Before emitting a test, the generator checks input bounds, proves that the selected bounds prevent partial-sum overflow, and compares the reference output with the mathematical matrix product for those concrete inputs. It also checks a minimum allocation of two operand tiles and one result tile against the declared memories. This minimum check does not prove a complete schedule, buffering policy or bank-conflict freedom.

The output is `program.mlir` plus `test.json`. MLIR uses an explicit signed extension before multiplication and accumulation. The test record contains deterministic inputs, exact expected outputs, the case requirements, and source identities. It records device execution as not checked. Reference outputs belong in the evaluator's inputs when this is connected to an agent experiment.

The Gemmini description additionally includes a partial-tile case and the original `64x128` by `128x64` matrix requirement. Whole-model quality policies remain separate from the exact integer checks on these matrix cases. Dataset and checkpoint identities must be fixed before whole-model qualification.

## Current scope

| Consumer | Gemmini | Atlas | MX-Gemmini |
| --- | --- | --- | --- |
| Four-view loading and validation | Supported | Supported | Supported |
| Instruction/payload records | 27 instructions | 99 instructions | 42 instructions |
| Raw bounded integer matrix tests | Supported | Not applicable | Not applicable |
| Floating-point tile checks | — | Ordered E4M3FN to BF16 and staged BF16 rows | Block-scaled E4M3FN, packed FP4 and FP6 LUT to BF16 |
| Dispatch analysis | Bounded product, epilogue and tile-reuse candidates | Bound matrix tiles, partial retention and last-axis rows | Bound MX tiles and FP8 shared-weight retention |
| Device compilation and execution | Selected raw integer tiles and product cases | MXU1 floating tile witnesses on CIRCT Arc | Block-scaled floating tile witnesses on Rocket Verilator |

MX-Gemmini separates floating-point precision from packed storage and host-visible allocation rows. Its source tiling bound budgets 64 BF16 results per accumulator allocation row in the selected 16-lane profile. Unknown bank geometry and weight-slot counts are recorded as `None`. The typed packed mapping checks the matrix storage and per-half scale and codebook capacity for multi-block reductions. The Rocket witnesses in [Notebook 02b](../examples/tutorials/02b-dispatch-and-native-validation.ipynb) show complete K64 reductions with block-major scales and one FP6 codebook per row or column pair.

The standalone test runs Python with `-I -S` to load Gemmini's authored spec and the other two portable descriptions, generate a Gemmini integer test, and round-trip a snapshot.

Instruction effects, aliasing, lifetimes and numerical equivalence must be bound and checked before these descriptions can justify fusion. A description's presence or a successful encoding check does not establish those properties. Unresolved requirements stay in their owning views, and unsupported numerical execution raises an error.


## Compare a spec with elaborated RTL

`merlin circt extract` writes facts and their supporting CIRCT operations and RTL locations. Then run
`merlin circt coverage FACTS_DIR --design SPEC --cca-target CCA_JSON --out coverage.json`.
The report records checked spec values, values that lack RTL corroboration, and extracted storage, compute, and packed-input observations that could be bound in the spec. [RTL walkthrough](../examples/tutorials/02a-rtl-and-numerical-validation.ipynb)

## Export a portable snapshot

Generate a Gemmini snapshot from its standalone authored files. The export saves the compiler views and their source hashes under the selected output directory.

```sh
SPEC=examples/designs/gemmini/spec
OUT=out/scratch/authored-gemmini
merlin design export "$SPEC" --out "$OUT/spec"
merlin design machine "$OUT/spec" --out "$OUT/machine"
merlin design generate "$OUT/spec" --case declared_workload --out "$OUT/reference"
merlin oot new "$OUT/oot" --target gemmini --flavor xdsl --levels tile,isa --design "$OUT/spec"
```

Notebook 02 runs this export and replays the generated tests. Gemmini derives geometry, instruction records, the raw integer equations and workload inputs from the files in `spec/`. The standalone matrix case uses SHAKE256 inputs and checks the result against an independent mathematical product. The partial tile and three-panel cases use fixed seeds.


Gemmini's extended numerical and software views bind accumulator exits to ISA fields and workload regression policies. The runnable commands for machine dialect generation, PyTorch capture, ATen coverage, dispatch analysis and regression are in [Deriving compiler artifacts](design-derivation.md).

## Bound tile operations

The optional `sw.tile_operations` table names a tile shape, required ISA instructions, and a function in `nums.tile_functions`. A scaled product also names a raw matrix mapping in `product`. The portable signatures and arithmetic are in [tile_functions.py](../src/merlin/contracts/numerics/tile_functions.py). The recipe pins the design and mapping. A static pack consumes BF16 and returns both E4M3 codes and a scalar i32 exponent. The scaled product consumes both results and per-channel weight exponents, restores a power-of-two scale, and truncates the bias sum to BF16. The sign clamp clears every word with its sign bit set. These operations require explicit numerical authorization. See [dispatch selection](dispatch-selection.md) for the optional chain schedule.
