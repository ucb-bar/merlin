# Design contracts

This package reads a design and validates it. Everything else in Merlin works on the plain data it produces. Reading a design needs only the Python standard library. The [design guide](../../../docs/01-describe-a-design/README.md) documents the format.

## Entry points

Load a bundled design, or the views of a flat snapshot. The [reader](io.py) loads the files and [Design](model.py) checks their cross-references:

```python
from merlin.contracts import load_design

design = load_design("examples/designs/gemmini/spec")
print(design.name, sorted(design.software["mappings"]))   # gemmini ['matmul']
```

Summarize a design from the checkout. The [CLI](cli.py) also calls [testgen](../testgen/README.md) for tests and capsules:

```sh
python -m merlin.contracts inspect examples/designs/atlas/spec
```

Check the instruction descriptions against the hardware:

```sh
merlin oot spec-test --target gemmini --out DIR
```

This [generates](../verification/command_cases.py) short programs for each described command from the design alone, runs them on the simulator of the design and compares every output byte with the prediction. Each field that a program leaves at zero is then given another value, so a missing restriction shows up as a mismatch. Run it after you change an instruction.

## Where to change what

| If you are changing… | Open |
|---|---|
| Scalar math, equivalence, accumulator exits or quantization | [numerics/](numerics/) · [Grid inference](numerics/formats.py) · [Frontend recipes](numerics/recipes.py) · [Quantization witnesses](numerics/proof.py) |
| Instruction encoding, issue restrictions, or register and stream rules | [isa/](isa/) · [Encoding and payloads](isa/encoding.py) · [What a command reads, writes and computes](isa/operands.py) · [Compiler policy](isa/policy.py) |
| Hardware traits, or the agreement between a design and CIRCT evidence | [hardware/](hardware/) · [Trait derivation](hardware/traits.py) · [Hardware facts](hardware/facts.py) |
| The machine or virtual-tile dialect generated for an OOT compiler | [dialects/](dialects/) · [Machine dialect](dialects/machine.py) · [Virtual tile dialect](dialects/virtual.py) |

## How an instruction is declared

In the [encoding of Gemmini](../../../examples/designs/gemmini/spec/isa_encoding.py), the class attribute names the command. Its function code and the fields of its source registers stay together:

```python
MoveOut = registers(host_address=whole, source=TransferTile)
MVOUT = Command(3, MoveOut, rtl="STORE_CMD")
```

The [catalog](../../../examples/designs/gemmini/spec/isa.py) attaches the behaviour to that declaration:

```python
@command.instruction()
def MVOUT(host: Annotated[Host, last.store], source: Local) -> None:
    "Store local rows to host. The accumulator holds wider numbers, which are scaled unless the full ones are asked for."
    host[:] = source
```

`Host` and `Local` are classes in the same file. They say once, for all commands, which rows the fields of an operand name and what happens on the way to them, such as the scaling when the accumulator is read. An `if` gives two cases. `assert`, with a reason, is a rule of the hardware: a program that breaks it is wrong. `assume` limits what the design describes: nothing is known about a program that goes beyond it.

Merlin runs the function once per case and keeps plain data, so checkers and generated repositories never call the code of a design. [Declare instructions](../../../docs/01-describe-a-design/declare-instructions.md) explains the notation in full.
