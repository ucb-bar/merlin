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

## Use the same files from SpecIR

With SpecIR explicitly available in the selected environment:

```sh
python tests/integration/contracts/check_shared.py examples/designs/gemmini/spec --specir
python tests/integration/contracts/check_shared.py examples/designs/atlas/spec --specir
python tests/integration/contracts/check_shared.py examples/designs/mx_gemmini/spec --specir
```

The example loads the public files through `merlin.contracts.load_design`. It passes instruction and scalar records to the installed SpecIR codecs and compares their results with Merlin's implementations.

Those checks establish that two consumers interpret the public records identically. They do not compare the records against the original authored design. For that second check, run the following in an environment containing both Merlin and the private source:

```sh
python tests/integration/contracts/check_source.py examples/designs/gemmini/spec --adapter examples/designs/gemmini/provenance/specir.py
python tests/integration/contracts/check_source.py examples/designs/atlas/spec --adapter examples/designs/atlas/provenance/specir.py
python tests/integration/contracts/check_source.py examples/designs/mx_gemmini/spec --adapter examples/designs/mx_gemmini/provenance/specir.py
```

`check_source.py` assembles the selected SpecIR design and compares instruction order, encodings, operand constraints, register effects and payloads alongside the configuration and facts selected by each adapter. It also imports the checked-in authored views and compares their word layouts with the source assembly. Atlas and Gemmini use `spec/isa_encoding.py` to assemble the catalog. Merlin reads Gemmini's encodings directly from the standalone specification.

The report lists public encoding extensions, including Atlas's legacy `DMA_CONFIG_ANY.channel` field and MX-Gemmini's RTL payload subfields. Atlas's base address remains shared. The selected MX RTL has no decoder for `MX_READ_SMEM`, so Merlin marks that form disabled. Separate checks compare Gemmini's scalar equations and the MX native projection packet trace.

To regenerate the machine dialects and a Gemmini reference case from the checked-in designs, run from the Merlin checkout:

```sh
for target in atlas gemmini mx_gemmini; do
    merlin design machine "examples/designs/$target/spec" --out "out/tools/design-refresh/$target"
done
merlin design generate examples/designs/gemmini/spec --case partial_tiles \
    --out out/tools/design-refresh/gemmini-cases/partial_tiles
```

## Current scope

| Consumer | Gemmini | Atlas | MX-Gemmini |
| --- | --- | --- | --- |
| Four-view loading and validation | Supported | Supported | Supported |
| Instruction/payload records | 27 instructions | 99 instructions | 42 instructions |
| Raw bounded integer matrix tests | Supported | Not applicable | Not applicable |
| FP8/BF16 numerical execution | Not applicable | Explicitly unsupported | Declared block-scaled BF16 golden (FP8 projection; FP4/FP6 refused) |
| Dispatch analysis | Bounded product, epilogue and tile-reuse candidates | No registered arithmetic rule | No registered arithmetic rule |
| Device compilation and execution | Raw, fused and batched matrix witnesses on Spike | Machine encoding cross-check | Unverified |

MX-Gemmini separates floating-point numerical precision from packed operand storage and host-visible allocation rows. Its source tiling bound budgets 64 BF16 results per accumulator allocation row in the selected 16-lane profile. Unknown bank geometry and weight-slot counts remain `None` with an explicit requirement, rather than guessed values. The capacity check does not establish bank-conflict freedom, native-loop legality, internal arithmetic layout, or space for scale/codebook windows.

The standalone test runs Python with `-I -S` to load Gemmini's authored spec and the other two portable descriptions, generate a Gemmini integer test, and round-trip a snapshot.

MX-Gemmini's projection golden comes from the declared floating-point rules rather than scalar equations. The evaluator accepts the nums view's product, lane, tile and E8M0 rule texts as a closed vocabulary and records the choices the view leaves open in `test.json`. Expected results are exact BF16 bits with +0 and -0 equal. The generator also bounds the golden's distance from the exact product of the same codes using the declared precisions. Inputs that reach undeclared overflow or nonfinite behavior are refused.

```sh
merlin design generate examples/designs/mx_gemmini/spec --case query_projection --out out/scratch/mx/query_projection
python -m merlin.testgen.matmul.block_scaled examples/designs/mx_gemmini/spec --out out/scratch/mx/first-examples
```

Instruction effects, aliasing, lifetimes and numerical equivalence must be bound and checked before these descriptions can justify fusion. A description's presence or a successful encoding check does not establish those properties. Unresolved requirements stay in their owning views, and unsupported numerical execution raises an error.

The optional integration tests use `SPECIR_SOURCE` for Atlas and Gemmini and `SPECIR_MX_SOURCE` for MX-Gemmini. Set `SPECIR_PYTHON` to override the interpreter. The source revisions and projection scope are recorded in each design's `provenance/sources.json`.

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

Atlas and MX-Gemmini also accept `--specir-source` on `export`, `machine`, `generate`, `workload`, `inspect`, `capsules` and `oot new`. The option loads a trusted SpecIR checkout in a child process. The existing target bindings are under `src/merlin/contracts/specir/`.

Gemmini's extended numerical and software views bind accumulator exits to ISA fields and workload regression policies. The runnable commands for machine dialect generation, PyTorch capture, ATen coverage, dispatch analysis and regression are in [Deriving compiler artifacts](design-derivation.md).
