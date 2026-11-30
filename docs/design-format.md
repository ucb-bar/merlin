# Shared design descriptions

Merlin reads four public views and a shared `config.py`. The files contain declarations, not compiler code or hardware implementations. The reader requires only Python's standard library and never imports SpecIR. SpecIR's existing instruction and scalar consumers accept the same resolved records. SpecIR's authored classes, decorators and hardware graphs are a richer representation, not the same source format as these public files.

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

No private decorator, architecture object, hardware block or callback is needed to read the public files. `load_design(path)` parses their declarations without executing modules. `write_design(design, fresh_path)` writes the same format, including configuration when present. The semantic digest covers all resolved views and configuration data, while separate file hashes identify their exact source bytes. Adding a configuration therefore changes the design identity even when the original four resolved views retain the same values.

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

The example loads the same public files through `merlin.contracts.load_design`. It passes their instruction records directly to `spec.compiler_isa` and their scalar records directly to `spec.core.scalar_values.ScalarFunction`. It compares the interpretations with Merlin's independent implementations. Neither project needs a second version of the public declarations for these consumers.

Those checks establish that two consumers interpret the public records identically. They do not compare the records against the original authored design. For that second check, run the following in an environment containing both Merlin and the private source:

```sh
python tests/integration/contracts/check_source.py examples/designs/gemmini/spec
python tests/integration/contracts/check_source.py examples/designs/atlas/spec --adapter examples/designs/atlas/provenance/specir.py
python tests/integration/contracts/check_source.py examples/designs/mx_gemmini/spec --adapter examples/designs/mx_gemmini/provenance/specir.py
```

Historical source comments refer to `examples/designs/check_source.py`. Its current location is `tests/integration/contracts/check_source.py`. Atlas and MX supply their source-specific adaptations from each design’s `provenance/specir.py`; the shared comparison otherwise requires exact instruction records.

`check_source.py` constructs the original selected design and compares its configuration constants, parameter domains, selected system parameters, instruction ordering, encodings, operand constraints, register effects and payloads with Merlin's description. Gemmini and Atlas numerical policy dictionaries are compared in full. The report records exact source-file hashes. MX has no source `config.py`, so its selected configuration is projected from `Mesh`, projection selection and the default system build. Its remaining numerical policy is not covered by this comparison. Separate tests compare the original Gemmini scalar equations and the MX native projection trace.

Atlas retains one explicit encoding extension from its historical emitter: `DMA_CONFIG_ANY.channel` exposes bits 14:12, which the source declares ignored. This field permits encoding existing emitter output. It does not select a channel-specific address base. The agreement checker permits only that exact additional field and reports it separately. Other differences fail the check.

This does not replace SpecIR's private hardware graph. Binding the public declarations to that graph remains a separate integration step. Private payload equations and loop-storage contracts omitted from the comparison are listed in the report. No public contract supplies dependency, arbitration or completion equations merely by naming them. Existing hardware assembly files have not been rewritten by this migration. Merlin's later readout, indexed-mapping and stream-verification additions remain explicit public extensions. A passing source check establishes agreement for its listed fields, not complete equivalence of every software, application or hardware behavior.

The source of hardware facts should remain the authored design. Merlin's files form its versioned public projection. Changes to shared facts should update that projection and pass the source check, rather than independently changing both representations. Platform completion and visibility, instruction effects, aliasing and numerical acceptance must be added as explicit public declarations when needed. Copying private `arch.py`, `sys.py`, hardware blocks or physical-design scripts would introduce a second implementation and is not required to read the public format.

## Current scope

| Consumer | Gemmini | Atlas | MX-Gemmini |
| --- | --- | --- | --- |
| Four-view loading and validation | Supported | Supported | Supported |
| Instruction/payload records | 27 instructions | 99 instructions | 42 instructions |
| Raw bounded integer matrix tests | Supported | Not applicable | Not applicable |
| FP8/BF16 numerical execution | Not applicable | Explicitly unsupported | Explicitly unsupported |
| Dispatch analysis | Bounded product, epilogue and tile-reuse candidates | No registered arithmetic rule | No registered arithmetic rule |
| Device compilation and execution | Raw, fused and batched matrix witnesses on Spike | Machine encoding cross-check | Unverified |

MX-Gemmini separates floating-point numerical precision from packed operand storage and host-visible allocation rows. Its source tiling bound budgets 64 BF16 results per accumulator allocation row in the selected 16-lane profile. Unknown bank geometry and weight-slot counts remain `None` with an explicit requirement, rather than guessed values. The capacity check does not establish bank-conflict freedom, native-loop legality, internal arithmetic layout, or space for scale/codebook windows.

The standalone test copies only the public reader, integer reference, test generator and the five files per design into an isolated directory. It starts Python with `-I -S`, so neither the repository nor site packages are on its search path. All three descriptions load, Gemmini's integer test is generated, and MX numerical execution refuses explicitly. No SpecIR, NumPy or xDSL module is imported by that check.

Instruction effects, aliasing, lifetimes and numerical equivalence must be bound and checked before these descriptions can justify fusion. A description's presence or a successful encoding check does not establish those properties. Unresolved requirements stay in their owning views, and unsupported numerical execution raises an error.

The optional integration tests use `SPECIR_SOURCE` and `SPECIR_PYTHON` to select an existing private checkout and interpreter. They additionally compare the public integer equations against the original captured Gemmini arithmetic at signed boundaries and deterministic random inputs. These checks do not modify or publish specIR.

Gemmini's extended numerical and software views bind accumulator exits to ISA fields and workload regression policies. The runnable commands for machine dialect generation, PyTorch capture, ATen coverage, dispatch analysis and regression are in [Deriving compiler artifacts](design-derivation.md).
