# Shared design descriptions

Merlin reads one public description split across four files. The files contain declarations, not compiler code or hardware implementations. The reader requires only Python's standard library and never imports specIR. SpecIR's existing instruction and scalar consumers accept the same records, with no per-design conversion of their fields.

| File | Public declaration | Responsibility |
| --- | --- | --- |
| `sw.py` | `SOFTWARE` | Selected configuration, memories, operation mappings, instruction controls and programming model |
| `nums.py` | `NUMERICS` | Formats, scalar arithmetic, reduction rules and numerical policy |
| `isa.py` | `ISA` | Ordered instruction encodings, source-register payloads and operand constraints |
| `app.py` | `APPLICATION` | Required cases, workload stages and output acceptance |

Address units carry byte sizes. Gemmini local rows contain 16 operand bytes or 64 accumulator bytes. Atlas VMEM operands use four-byte words, while vector storage also has a 32-byte line view. These units are explicit in `SOFTWARE.address_spaces`; consumers must not treat an encoded row, word or line address as a byte address.

The enclosing schema is `merlin.design`. Each view carries its own schema (`merlin.design.sw`, `merlin.design.nums`, `merlin.design.isa`, `merlin.design.app`, and `merlin.design.config` for `config.py`) and the same target identity. `merlin.contracts.Design.validate()` checks the cross-references, instruction fields, controls, memory geometry, numerical signatures and test mappings. This is description validation, not a proof of correspondence with RTL.

## Authoring

The files can contain a docstring, assignments, lists, dictionaries, bounded integer arithmetic and imports between these four views. The only other permitted imports are the public constructors `signed`, `unsigned`, `floating`, `scalar` and `fields` from `merlin.contracts`. Unsigned formats also describe raw storage words and packed operand bytes without asserting integer arithmetic. A scalar constructor captures a restricted integer expression into a record. It does not execute that expression as Python.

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

No private decorator, architecture object, hardware block or callback is needed to read the public files. `load_design(path)` parses their declarations without executing modules. `write_design(design, fresh_path)` writes the same format. The semantic digest covers all four resolved views, while separate file hashes identify their exact source bytes.

## Inspect and generate a test

```sh
merlin design inspect examples/designs/gemmini/spec
merlin design generate examples/designs/gemmini/spec \
  --case three_panels --out out/design-tests/gemmini/three-panels
```

The standalone entry `python -m merlin.contracts` accepts the same subcommands without loading the other Merlin tools.

The Gemmini example multiplies `16x48` and `48x16` signed-byte matrices. Its mapping selects 16-element reduction panels. The reference evaluates the declared 20-bit MAC and 32-bit accumulator equations. Before emitting a test, the generator checks input bounds, proves that the selected bounds prevent partial-sum overflow, and compares the reference output with the mathematical matrix product for those concrete inputs. It also checks a minimum allocation of two operand tiles and one result tile against the declared memories. This minimum check does not prove a complete schedule, buffering policy or bank-conflict freedom.

The output is `program.mlir` plus `test.json`. MLIR uses an explicit signed extension before multiplication and accumulation. The test record contains deterministic inputs, exact expected outputs, the case requirements, and source identities. It records device execution as not checked. Reference outputs belong in the evaluator's inputs when this is connected to an agent experiment.

The Gemmini description additionally includes a partial-tile case and the original `64x128` by `128x64` matrix requirement. Whole-model quality policies remain separate from the exact integer checks on these matrix cases. Dataset and checkpoint identities must be fixed before whole-model qualification.

## Use the same files from SpecIR

With SpecIR explicitly available in the selected environment:

```sh
python examples/designs/check_shared.py examples/designs/gemmini/spec --specir
python examples/designs/check_shared.py examples/designs/atlas/spec --specir
python examples/designs/check_shared.py examples/designs/mx_gemmini/spec --specir
```

The example loads the same public files through `merlin.contracts.load_design`. It passes their instruction records directly to `spec.compiler_isa` and their scalar records directly to `spec.core.scalar_values.ScalarFunction`. It compares the interpretations with Merlin's independent implementations. Neither project needs a second version of the public declarations for these consumers.

This does not replace SpecIR's private hardware graph. Binding the shared declarations to that graph remains a separate integration step. In particular, no public contract currently supplies the private dependency, arbitration or completion equations merely by naming them. Existing hardware assembly files have not been rewritten by this migration.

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

The standalone test copies only the public reader, integer reference, test generator and the four files per design into an isolated directory. It starts Python with `-I -S`, so neither the repository nor site packages are on its search path. All three descriptions load, Gemmini's integer test is generated, and MX numerical execution refuses explicitly. No specIR, NumPy or xDSL module is imported by that check.

Instruction effects, aliasing, lifetimes and numerical equivalence must be bound and checked before these descriptions can justify fusion. A description's presence or a successful encoding check does not establish those properties. Unresolved requirements stay in their owning views, and unsupported numerical execution raises an error.

The optional integration tests use `SPECIR_SOURCE` and `SPECIR_PYTHON` to select an existing private checkout and interpreter. They additionally compare the public integer equations against the original captured Gemmini arithmetic at signed boundaries and deterministic random inputs. These checks do not modify or publish specIR.

Gemmini's extended numerical and software views bind accumulator exits to ISA fields and workload regression policies. The runnable commands for machine dialect generation, PyTorch capture, ATen coverage, dispatch analysis and regression are in [Deriving compiler artifacts](design-derivation.md).
