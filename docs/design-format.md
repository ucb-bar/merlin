# Shared design descriptions

Each bundled design in `examples/designs/<name>/spec/` (Gemmini, Atlas and MX-Gemmini) is a Python package whose `__init__.build()` assembles its compiler contract using Merlin and the Python standard library. Give that directory directly to Merlin. The declarations below describe the flat format used by portable exports and custom designs. Merlin reads those files as data.

| File | Public declaration | Responsibility |
| --- | --- | --- |
| `config.py` | `CONFIG` | Selected parameters, named constants, derived geometry and parameter domains |
| `sw.py` | `SOFTWARE` | Memories, operation mappings, instruction controls and programming model, using the selected configuration |
| `nums.py` | `NUMERICS` | Formats, scalar arithmetic, reduction rules and numerical policy |
| `isa.py` | `ISA` | Ordered instruction encodings, source-register payloads and operand constraints |
| `app.py` | `APPLICATION` | Required cases, workload stages and output acceptance |

An `ISA` instruction row may also carry `compiler_use`: `{'policy': 'forbidden' | 'allowed', 'reason': ...}`, whether the design's compilers (Merlin's backend and an agent's compiler) may emit that instruction. A row without it is allowed. A forbidden instruction stays in the ISA, so tools still decode, generate and recognize it; Merlin's compiler refuses it, the agent experiments grade it, and every refusal cites `isa.<id>.compiler_use` (`merlin.contracts.isa.policy`). Gemmini forbids its hardware loops, `LOOP_WS` and `LOOP_CONV_WS` with their configuration commands. MX-Gemmini marks the same loops, and its MX-only loop configuration commands, `allowed`: its projection is a native loop. `merlin design machine` keeps every instruction as an op and carries the policy: each operation of `machine.json` repeats its instruction's `compiler_use`, and a forbidden op's TableGen summary and xDSL docstring say so. The policy is part of the ISA view that `isa_sha256` hashes, so changing it makes generated dialects stale. The field is Merlin's annotation, not a hardware fact.

Address units carry byte sizes. Gemmini local rows contain 16 operand bytes or 64 accumulator bytes. Atlas VMEM operands use four-byte words, while vector storage also has a 32-byte line view. These units are explicit in `SOFTWARE.address_spaces`; consumers must not treat an encoded row, word or line address as a byte address.

`SOFTWARE.storage_resources` optionally declares physical storage controlled by hardware, such as MX-Gemmini's scale memory. Each record gives `bytes`, `banks`, `row_bytes`, and the exact `rtl_fact` identifier in the CIRCT extraction. When RTL is supplied, Merlin requires the named storage fact and compares capacity, bank count, row width and bank depth. The schedule machine records the comparison in its provenance. These resources are outside the allocatable memories used for tile placement. Logical windows, banking conflicts and timing require their own checks.

A row reduction in `SOFTWARE.elementwise_mappings` fills each output row with the reduced value. Its `columns` count is a power of two.

A `NUMERICS.elementwise` row for `add`, `subtract`, or `multiply` can name a BF16 `nan` word. The lane then computes in f32, rounds once by `nearest_even` or `truncate`, and returns that word for every NaN. `row_sum_f32_tree_broadcast` also needs the word. A row without it describes a plain BF16 operation with a scalar operand.

A `NUMERICS.elementwise` row with `rounding` set to `table` names one unary operation in `operations` and uses a raw BF16 `format`. Its identifier must be distinct from the built-in operations. `words_xz` is a base64-encoded XZ stream of 65,536 little-endian BF16 output words indexed by the unsigned input word. `sha256` is the hexadecimal digest of the uncompressed bytes. Merlin checks the length and digest and binds the operation to one instruction in `SOFTWARE.elementwise_mappings`.

`SOFTWARE.row_programs` optionally declares named instruction sequences. Each program gives a nonempty list of distinct `inputs` and an ordered, nonempty list of `stages`. A stage is `[result, instruction, operand]` or `[result, instruction, lhs, rhs]`. Inputs and results are unique identifiers. Each operand names an input or earlier result, or gives a literal 16-bit word from 0 through 65535. The last stage produces the program result. Merlin checks operand order, instruction names, and compiler-use policy. `emit_rows` takes a declared program or one that a backend generates in the same form, and checks both alike. On complete BF16 tiles it expands each stage to its checked elementwise body before automatic placement. Each instruction needs a unique full-tile mapping. Binary stages support a raw word on either side. The operations `row_sum_f32_tree_broadcast` and `row_max_total_broadcast` fill each output row with the reduced value. Complete rows need no padding.

A `NUMERICS.elementwise` row with `rounding` set to `function` takes its arithmetic from a scalar record of the design. `function` names the record in `NUMERICS.functions`, and `output` names the format of the result, which is BF16, E4M3, or signed 32-bit. The first argument of the record is the BF16 word of the lane, declared as an unsigned 16-bit port, or a signed 32-bit port. It may have a second one that applies to the whole tile. An unsigned 8-bit port is a literal byte that the program names, and a signed 32-bit port is one cell of shape `[1, 1]`. A record of two signed 32-bit ports reads two such cells, which may be the same one, and its lane fills a whole tile with the result. The `format` of its row is signed 32-bit. A row with `reduction` set to `maximum` returns the largest signed 32-bit result of a whole tile in one such cell. It starts from the least `i32` or from a second operand, a seed, so a chain over several tiles returns their common maximum. The identifier in `operations` must be distinct from the built-in operations. Merlin lowers the record to `i64` operations of the `arith` dialect, builds the loops, and places a lane only if its operations equal those of the record. Without a design Merlin checks the loops and reports a digest of the operations, because it cannot know the function. A record holds at most 128 different expressions, and a design whose record no lane could hold is refused when it is loaded.

`SOFTWARE.move_mappings` optionally declares static moves that a unit can do. A row gives the element `formats` by their names in `NUMERICS.formats`, the two sizes of the `tile` that the moves write, and the `instructions` that move the elements. Such a dispatch holds only reshapes, transposes, slices, concatenations, fills with positive zero, and generic operations that yield their input. Every element keeps its bits. `tensor.cast`, `tensor.reshape`, and `tensor.pad` are refused, so a backend writes them as one of these first. Merlin proposes no move. A backend chooses its moves in the capture and marks them with `mark` of `merlin.compiler.discovery.moves`.

```mlir
// SOFTWARE.move_mappings: {"copies": {"formats": ["code"], "tile": [32, 32], "instructions": ["LOAD", "STORE"]}}
%both = tensor.concat dim(1) %b, %a {merlin.region = {group = 0, mapping = "copies", sha256 = "f5633e..."}}
%left = tensor.extract_slice %both[0, 16] [32, 32] [1, 1] {merlin.region = {..., outputs = array<i64: 0>}}
%right = tensor.extract_slice %both[0, 32] [32, 32] [1, 1] {merlin.region = {..., outputs = array<i64: 1>}}
```

`mark([both, left, right], [left.results[0], right.results[0]], 0, "copies")` writes these marks. Each operation of the group carries the attribute `merlin.region` with the group number, the mapping, and one SHA-256. An operation that makes outputs also lists their numbers, and the placed call returns the outputs in that order. Its inputs are the tensors that the group reads, in the order in which its operations first use them, here `%b` and then `%a`. The digest covers the element type, the shapes, and for each output element the number of the input element that it copies, counted from 1 over all inputs, with 0 for a fill. It does not say which values the inputs are, so only a check of the values shows that two inputs traded places after the mark.

Fusion never joins two operations with different marks. After normalization Merlin reads the operations that still carry a mark and proves the digest and the design row again. A proved group is one candidate, which a plan can place or keep on the host, and none of its operations belongs to another candidate. A group that a rewrite changed, or that is not in the entry block, stays on the host, and the refusals of the dispatch search give the reason. A group that lost all its marks gives no refusal, so a backend compares the calls with the groups that it marked. The proof covers what a call copies and not how a backend does it. Such a call needs the backend's own proof of its commands, and `probe` draws no program for `dispatch_move`.

`transpose_e4m3` is the one lane operation that reads E4M3 codes, so its `NUMERICS.elementwise` row names the raw E4M3 `format` and `exact` rounding. Element `(j, i)` of the result is element `(i, j)` of the tile, and every code keeps its byte.

The enclosing schema is `merlin.design`. Each view carries its own schema (`merlin.design.sw`, `merlin.design.nums`, `merlin.design.isa`, `merlin.design.app`, and `merlin.design.config` for `config.py`) and the same target identity. `merlin.contracts.Design.validate()` checks the cross-references, instruction fields, controls, memory geometry, numerical signatures and test mappings. This is description validation, not a proof of correspondence with RTL.

## Bundled design packages

The three bundled packages share one layout. Each file holds the same kind of declaration in every design:

| File | Declares |
| --- | --- |
| `config.py` | The selected build as a frozen `<Design>Config` dataclass, and `configuration(cfg, ...)` |
| `isa_encoding.py` | Typed fields (`OperandField`, `bits`) and `<Design>Encoding`, with one nested class per command group |
| `isa.py` | `<Design>ISA(InstructionCatalog)`, with one method per command group in decode order; `ISA` is the built catalog |
| `nums.py` | Formats and lane arithmetic, and `numerics(...)` |
| `sw.py` | `<Design>Target`, whose `software(parameters)` binds operation mappings to instructions and memories |
| `app.py` | Workloads and reference cases, and `application(...)` |
| `__init__.py` | `build()`, which assembles the five views and pins the configuration their layouts were derived from |

Atlas families select on RV32 fields such as `funct3` and `funct7` and name the registers each instruction uses. Gemmini and MX-Gemmini declare RoCC commands: each one selects a `funct` value and names the `rs1` and `rs2` fields it reads (`SourceRegisters`).

## Authoring

The files can contain a docstring, assignments, lists, dictionaries, bounded integer arithmetic and imports between the views and `config.py`. Integer `min`, `max`, `bit_length`, scalar comparisons and conditional constants are also interpreted as data. Configuration assertions check boolean expressions without executing Python statements. The only other permitted imports are the public constructors `signed`, `unsigned`, `floating`, `scalar` and `fields` from `merlin.contracts`. Unsigned formats also describe raw storage words and packed operand bytes without asserting integer arithmetic. A scalar constructor captures a restricted integer expression into a record. It does not execute that expression as Python.

`CONFIG` uses `merlin.design.config`. Its `parameters` dictionary is the selected software configuration, imported directly by `sw.py`. Its `constants` dictionary records named source facts, including derived row counts and address widths. `domains` distinguishes architectural, microarchitectural, derived and fixed parameters. A finite `values` list describes source-supported choices, not a claim that Merlin has qualified every choice. For example, Gemmini declares mesh dimensions 8 and 16, but the shipped instruction layout is the selected 16-lane snapshot.

The ISA contains a fixed `configuration_sha256` over the canonical `constants`, `parameters` and `domains` dictionaries. The reader rejects changed configuration data paired with that old catalog. Selecting a different hardware configuration requires regenerating the instruction fields and checking the resulting description against its source. Recomputing the hash alone is not qualification. In a flat description the hash is fixed data; calculating it inside `isa.py` would hide stale layouts. A bundled package's `build()` derives the instruction layouts and the hash from the same configuration object. A description without `config.py` must also omit the ISA configuration binding.

For example, Gemmini's `nums.py` declares the operand and intermediate widths once and captures its MAC equation:

```python
MAC = scalar(
    "mac", [("lhs", 8, True), ("rhs", 8, True), ("partial", 20, True)],
    [20, True], "((partial + lhs * rhs + sign) & mask) - sign",
    constants={"sign": 1 << 19, "mask": (1 << 20) - 1},
)
```

The emitted scalar record has `name`, `arguments`, `result` and `expression`. Binary intermediate expressions wrap to signed i64. A right shift is arithmetic and takes a constant amount from 0 to 63. Arguments have explicit widths and signedness, and the return is narrowed to its declared type. This first evaluator covers pure scalar integer equations. It supplies no floating-point or arbitrary-function fallback.

`isa.py` uses `fields` for rows of `(name, low bit, width, optional constraints)`. Shared layouts are declared once and referenced by instruction records. The public codec validates layout, bounds, alignment, selector consistency and decoder priority. It does not evaluate the hardware's command preconditions or completion events.

`load_design(path)` assembles a design package shipped with the checkout and parses any other directory as flat declarations. `write_design(design, fresh_path)` exports the public format as a flat directory, including configuration when present. The semantic digest covers all resolved views and configuration data. The file hashes identify the public inputs used by the compiler.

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
| Loading and validation of all views | Supported | Supported | Supported |
| Instruction/payload records | 27 instructions | 99 instructions | 42 instructions |
| Raw bounded integer matrix tests | Supported | Not applicable | Not applicable |
| Floating-point tile checks | — | Ordered E4M3FN to BF16 on MXU1 | Block-scaled E4M3FN, packed FP4 and FP6 LUT to BF16 |
| Dispatch analysis | Bounded product, epilogue and tile-reuse candidates | Bound MXU1 tiles and partial retention | Bound MX tiles and FP8 shared-weight retention |
| Device compilation and execution | Selected raw integer tiles and product cases | MXU1 floating tile witnesses on CIRCT Arc | Block-scaled floating tile witnesses on Rocket Verilator |

MX-Gemmini separates floating-point precision from packed storage and host-visible allocation rows. Its source tiling bound budgets 64 BF16 results per accumulator allocation row in the selected 16-lane profile. Unknown bank geometry and weight-slot counts are recorded as `None`. The typed packed mapping checks the matrix storage and per-half scale and codebook capacity for multi-block reductions. The Rocket witnesses in [Notebook 02b](../examples/tutorials/02b-dispatch-and-native-validation.ipynb) show complete K64 reductions with block-major scales and one FP6 codebook per row or column pair.

The standalone test runs Python with `-I -S` to load the three bundled design packages, generate a Gemmini integer test, and round-trip a snapshot.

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
