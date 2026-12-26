# Shared design descriptions

Each bundled design in `examples/designs/<name>/spec/` (Gemmini, Atlas and MX-Gemmini) is a Python package whose `__init__.build()` assembles its compiler contract using Merlin and the Python standard library. Give that directory directly to Merlin. The declarations below describe the flat format used by portable exports and custom designs. Merlin reads those files as data.

| File | Public declaration | Responsibility |
| --- | --- | --- |
| `config.py` | `CONFIG` | Selected parameters, named constants, derived geometry and parameter domains |
| `sw.py` | `SOFTWARE` | Memories, operation mappings, instruction controls and programming model, using the selected configuration |
| `nums.py` | `NUMERICS` | Formats, scalar arithmetic, reduction rules and numerical policy |
| `isa.py` | `ISA` | Ordered instruction encodings, source-register payloads and operand constraints, the CSRs, and the operations with their data formats |
| `app.py` | `APPLICATION` | The data formats of the matrix products, required cases, workload stages and output acceptance |

An `ISA` instruction row may also carry `compiler_use`: `{'policy': 'forbidden' | 'allowed', 'reason': ...}`, whether the design's compilers (Merlin's backend and an agent's compiler) may emit that instruction. A row without it is allowed. A forbidden instruction stays in the ISA, so tools still decode, generate and recognize it; Merlin's compiler refuses it, the agent experiments grade it, and every refusal cites `isa.<id>.compiler_use` (`merlin.contracts.isa.policy`). Gemmini forbids its hardware loops, `LOOP_WS` and `LOOP_CONV_WS` with their configuration commands. MX-Gemmini marks the same loops, and its MX-only loop configuration commands, `allowed`: its projection is a native loop. `merlin design machine` keeps every instruction as an op and carries the policy: each operation of `machine.json` repeats its instruction's `compiler_use`, and a forbidden op's TableGen summary and xDSL docstring say so. The policy is part of the ISA view that `isa_sha256` hashes, so changing it makes generated dialects stale. The field is Merlin's annotation, not a hardware fact.

Address units carry byte sizes. Gemmini local rows contain 16 operand bytes or 64 accumulator bytes. Atlas VMEM operands use four-byte words, while vector storage also has a 32-byte line view. These units are explicit in `SOFTWARE.address_spaces`; consumers must not treat an encoded row, word or line address as a byte address.

`SOFTWARE.storage_resources` optionally declares physical storage controlled by hardware, such as MX-Gemmini's scale memory. Each record gives `bytes`, `banks`, `row_bytes`, and the exact `rtl_fact` identifier in the CIRCT extraction. When RTL is supplied, Merlin requires the named storage fact and compares capacity, bank count, row width and bank depth. The schedule machine records the comparison in its provenance. These resources are outside the allocatable memories used for tile placement. Logical windows, banking conflicts and timing require their own checks.

The enclosing schema is `merlin.design`. Each view carries its own schema (`merlin.design.sw`, `merlin.design.nums`, `merlin.design.isa`, `merlin.design.app`, and `merlin.design.config` for `config.py`) and the same target identity. `merlin.contracts.Design.validate()` checks the cross-references, instruction fields, controls, memory geometry, numerical signatures and test mappings. This is description validation, not a proof of correspondence with RTL.

## Bundled design packages

The four bundled packages share one layout. Each file holds the same kind of declaration in every design:

| File | Declares |
| --- | --- |
| `config.py` | The selected build as a frozen `<Design>Config` dataclass, and `configuration(cfg, ...)` |
| `isa_encoding.py` | Typed fields (`OperandField`, `bits`) and `<Design>Encoding`, with one nested class per command group |
| `isa.py` | `<Design>ISA(InstructionCatalog)`, with one method per command group in decode order; `ISA` is the built catalog |
| `isa_operations.py` | The CSRs, what each instruction writes to them, and the operations |
| `nums.py` | Formats and lane arithmetic, and `numerics(...)` |
| `sw.py` | `<Design>Target`, whose `software(parameters)` binds operation mappings to instructions and memories |
| `app.py` | Workloads and reference cases, and `application(...)` |
| `__init__.py` | `build()`, which assembles the five views and pins the configuration their layouts were derived from |

Atlas families select on RV32 fields such as `funct3` and `funct7` and name the registers each instruction uses. Gemmini and MX-Gemmini declare RoCC commands: each one selects a `funct` value and names the `rs1` and `rs2` fields it reads (`SourceRegisters`). NVDLA fetches no instructions: each one is a register access of the host, and its fields are those of the register.

## Data formats, CSRs and operations

**Formats.** `nums.py` describes every number format with one class, [`DataFormat`](../src/merlin/contracts/numerics/data_format.py): an element type (any exponent and mantissa split, or an integer), optional shared scales, and an optional codebook. A scale covers a block of elements, along any axes. MXFP8 is E4M3 with one E8M0 scale per 32 elements; per-tensor int8 is an integer with one scale over all axes. The name `bytes` stands for data that an instruction does not interpret.

**CSRs.** `ISA.csrs` lists the state that a device keeps from one instruction to the next, such as the operand formats that MX-Gemmini's `CONFIG` sets. A CSR is named after the settings it holds, such as `formats` or `load_settings`. A load itself is an operation, and it reads `load_settings`. Each instruction lists the CSR fields it writes ([`csr.py`](../src/merlin/contracts/isa/csr.py)). A CSR can have several copies (`count`). The `index` of a write names the operand that selects the copy, or it is a number if the instruction always reaches the same one.

An operation can change CSRs too, in its own `csr_writes`. Such a value can be the name of a CSR or copy, and then it is what this one held before. NVDLA's register groups are described this way: a launch uses up the group that was configured, so the two copies trade places, and `lower` writes only what differs from the group that comes next.

**Operations.** `ISA.operations` says what the instructions compute ([`operations.py`](../src/merlin/contracts/isa/operations.py)). An operation has:

- a `kind`, such as `matmul`, `add` or `quantize`. [`computations.py`](../src/merlin/contracts/isa/computations.py) lists the computations that an accelerator can reasonably do, each with its meaning in NumPy. The names are linalg and math names, never the name of a target or of a PyTorch operator. `merlin design aten` links every entry to the ATen operators that do exactly this, and to the ones that contain it as a part once the compiler has lowered them. An instruction that does several in a row has `steps` instead. A step can name its inputs, its attributes (an axis, a slope, the amounts of a pad) and its result, for masks, table lookups, padding and several results.
- its operands, with their indices and the memories they can be in. An operand that is stored in parts has an argument for the address of each part, whose text says what the part holds. The INT32 bias of NVDLA has two, `bias` and `bias_high`. A scale can have an index too: `[n]` is a number for each column, which a compiled program gets when it runs.
- its instructions. Their fields are the arguments of the operation: sizes, addresses, row pitches and options. They are passed with every use.
- its `limits`: how much a use takes of each size that the hardware is built with.
- a `tolerance`, if its results are not exact. It names an entry of `tolerances` in `nums.py`, such as `{"relative": 0.02, "absolute": 2.0**-126}`. A test accepts a result that is at most `relative` times the exact value plus `absolute` away. An operation without a tolerance has to match `nums.py` bit for bit.
- the CSRs it reads. An instruction that writes one of them must come before the operation, and nothing else has to be said about their order.
- `formats`, one row for each combination of operand formats the hardware has, with the CSR and field values that select it.

`lower(design, uses)` turns a list of uses into instructions. It writes a CSR only when the next operation needs another value.

A mapping in `sw.py` says how a compiler uses the array for one tile of a matrix product. The compiler gets it only if operations that it may use multiply this tile, bring the operands to it and store the result ([`mappings.py`](../src/merlin/contracts/isa/mappings.py)). Block-scaled products reach a compiler as such tiles. All others reach it whole, and it cuts them itself.

**When a result is correct.** The rule below is a current heuristic. It will be refined later.

- A result has to equal the reference in `nums.py`. This holds for matrix products, conversions and moves.
- A result of a vector unit may be 2 % away, because these units use approximation tables. The number is the `vector` entry of `tolerances`.
- PyTorch computes the same results as a second check, because the first one cannot find a mistake in `nums.py` itself. They have to agree within 5 %. A matrix product cuts off low bits in many places, so there the products of a format row are compared together, on ordinary data. The number is `TOLERANCE` in [`pytorch.py`](../src/merlin/testgen/isa/pytorch.py).

**What the optional ISA tests need.** These tests check the description itself. They are extra: a compiler is generated and graded without them, and later passes for verification may add more. `merlin design isa-tests SPEC --out DIR` writes the tests of a design from its operations, and `--run` runs them on the functional simulator. Besides what is listed above, it reads:

- the `layout` of an operand: the order of its elements in memory, outermost first. Two rows of four-bit elements in one byte are `["m / 2", "k", "m % 2"]`. An operand without a layout has the order of its indices.
- `products` in `nums.py`: `sums` has the type of the partial sum after each product, as `[exponent bits, fraction bits]` or as a number of integer bits. `overflow` says what a sum beyond its type becomes (`infinity`, `saturate` or `wrap`), and `total` names the format in which the sum ends.
- `conversions` in `nums.py`, for a device that does not simply round to the nearest element: `rounded_first_to` is a format it rounds to before, and `negative_zero` says whether the result can be one. For an integer format, `ties: "away"` rounds halves away from zero. The default is `"even"`. `tolerance` names the entry of `tolerances` that a program may be off by if it rounds in another way, or if its scale is not a number that the scale format of the design has. Merlin then gives its integer operations to the device with the nearest scale. Without this entry it only does so if the results are equal. The tolerance holds for each operation by itself, on the same inputs. How far the outputs of a whole program are off is reported and has no limit, because later operations can make a difference of 1 larger ([check](lowering.md#check)).

The tests are the same for every design. Only the way a command reaches the device differs, and the description decides it:

- If instructions have payloads, a host program sends them, and the engine is a host simulator such as Spike.
- If they are plain instruction words, the device fetches them itself, and the test is an image of its instruction memory with a file of host memory. The operands reach local memories and registers through the copy operations of the design. The `registers` of an operation say what its scalar registers hold. After every instruction come the `wait_instructions` of `sw.py`. The scalar core has to be a RISC-V core with `lui`, `addi` and `ecall`. The engine is an option with the driver `device-image` in `sims/functional.json`: its `run` holds the arguments of the simulator, the address of the memory file and how a run has to end.

A result that the description does not determine is not tested, and the report gives the reason. The report counts a result without any determined element, such as the square roots of negative numbers alone, under `not compared`.

**Size limits.** `config.py` holds every size of the hardware: the rows of each memory, the bytes of one transfer, and what one hardware loop can use of a memory it shares with the next loop. An operation names these constants and says how much it takes of each, as an expression over its arguments:

```python
"limits": {"SCRATCHPAD_ROWS": ["a + m", "b + k"], "ACCUMULATOR_ROWS": ["c + m"]}
```

The number is written once, in `config.py`. Another build of the hardware changes only that file. The limits are used in these places:

- `lower` refuses a use that takes more than there is, and says which size it exceeds.
- `largest(design, use, index, most)` gives the largest legal size of one index, and `refusal(design, use)` gives the reason why a use is not possible, or `None`. A compiler calls them to choose tile sizes. The addresses may still be unknown at that point.
- The host lowering of MX-Gemmini chooses its loops this way (`NativeProjection.tiling` in its `sw.py`), and Merlin's check of deep packed tiles does the same.
- `merlin design inspect` prints the sizes, and the hardware facts carry them as `limits.<NAME>`.

**Choosing formats.** `APPLICATION.formats` picks the formats of the matrix products: one default, and alternatives for the layers whose names match a pattern, as in `{"default": "mxfp8", "alternatives": [("mxfp4", ["*.mlp.*"])]}`. The first alternative that matches applies. The two products inside an attention have the name of the attention itself, so `*.self_attn*` finds them and `*.self_attn.*` does not. Merlin refuses a format that no operation of the design multiplies ([`format_choice.py`](../src/merlin/contracts/format_choice.py)). On MX-Gemmini the default also names the tile of the examples, so it has to be a format with a projection in `nums.py`. Plain `mxfp6` has none and can only be an alternative.

**Block scales: what software chooses and what the hardware fixes.** Elements of a block-scaled format share one scale per block. Whoever converts the data picks the scales. The three parts are written in three places:

| What | Decided by | Written in |
| --- | --- | --- |
| The scales of data that software converts: the weights, and activations that the host converts | software | `formats["scales"]` in `app.py` |
| The scales of data that the device converts | hardware | `scale_rules` in `nums.py`. An operation names its rule with `scale_rule` |
| How products are rounded and added, and where a partial sum ends | hardware | `products` in `nums.py`. A contraction names its rule with `product` |

In `app.py`, a format that is not listed gets the default of TorchAO's MX inference config (`rceil`): the smallest power of two that keeps the block inside the format. `{"mxfp8": "requantizer"}` follows a rule of `nums.py`. `{"mxfp4": {"mode": "rceil", "max_pos": 4.0}}` names one of TorchAO's modes (`floor`, `ceil`, `even`, `rceil`), here with a smaller largest value. `{"mxfp4": {"activations": "requantizer"}}` sets one operand and leaves the other at the default.

[`block_scales.py`](../src/merlin/contracts/block_scales.py) connects the two sides:

- `scale_rule(design, name, operand)` gives the rule of software with every number filled in.
- `device_conversions(design, name, rule)` lists the operations that can do this conversion on the device. A rule that differs from the hardware's has none, so the host has to convert.
- `headroom(design, name)` says how many products of the largest elements the hardware can add before the sum becomes infinite. Merlin refuses a choice without room for a single one. `merlin design inspect` prints the number for every format in use.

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

The emitted scalar record has `name`, `arguments`, `result` and `expression`. Binary intermediate expressions wrap to signed i64. Arguments have explicit widths and signedness, and the return is narrowed to its declared type. This first evaluator covers pure scalar integer equations. It supplies no floating-point or arbitrary-function fallback.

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
merlin oot new "$OUT/oot" --target gemmini --flavor xdsl --levels auto --design "$OUT/spec"
```

Notebook 02 runs this export and replays the generated tests. Gemmini derives geometry, instruction records, the raw integer equations and workload inputs from the files in `spec/`. The standalone matrix case uses SHAKE256 inputs and checks the result against an independent mathematical product. The partial tile and three-panel cases use fixed seeds.


Gemmini's extended numerical and software views bind accumulator exits to ISA fields and workload regression policies. The runnable commands for machine dialect generation, PyTorch capture, ATen coverage, dispatch analysis and regression are in [Deriving compiler artifacts](design-derivation.md).
