# Design contracts

Start with `from merlin.contracts import load_design`. The [reader](io.py) loads a bundled design package or the declarative views of a flat snapshot. [Design](model.py) validates their cross-references. Reading a design requires only the Python standard library.

Follow [fusion and dispatch discovery, numerical recipe selection, and OOT capture](../../../docs/fusion-dispatch-quantization.md) from a PyTorch test through workload placement.

| If you are changing… | Open |
|---|---|
| Scalar math, equivalence, accumulator exits, or quantization | [numerics/](numerics/) · [Grid inference](numerics/formats.py) · [Frontend recipes](numerics/recipes.py) · [Quantization witnesses](numerics/proof.py) |
| Instruction encoding, issue restrictions, or register and stream rules | [isa/](isa/) · [Encoding and payloads](isa/encoding.py) · [What a command reads, writes and computes](isa/operands.py) · [Compiler policy](isa/policy.py) |
| Hardware traits or the agreement between a design and CIRCT evidence | [hardware/](hardware/) · [Trait derivation](hardware/traits.py) · [Hardware facts](hardware/facts.py) |
| The machine or virtual-tile dialect generated for an OOT backend | [dialects/](dialects/) · [Machine dialect](dialects/machine.py) · [Virtual tile dialect](dialects/virtual.py) |

Run `python -m merlin.contracts inspect examples/designs/atlas/spec` from the checkout to inspect an example. The [CLI](cli.py) also calls [testgen](../testgen/) for workload tests and capsules. The design format and numerical declarations are documented in the [design guide](../../../docs/design-format.md).

`merlin oot spec-test --target gemmini --out DIR` checks the instruction descriptions against the hardware. It [generates](../verification/command_cases.py) short programs for each described command from the spec alone, runs them on the design's simulator, and compares every output byte with the spec's prediction. Each field that a program leaves at zero is then given another value, so a missing restriction shows up as a mismatch. Run it after changing an instruction.

A spec says what a command does with a short Python function, as an ISA manual does with pseudo-code:

```python
@command("MVOUT", funct=3, operands=tiles.move_out)
def mvout(host: Host[last.store], source: Local):
    "Store local rows to host."
    host[:] = source
```

`Host` and `Local` are classes in the same spec. They say once, for all commands, which rows an operand's fields name and what happens on the way to them, such as the scaling when the accumulator is read. An `if` gives two cases. `assert`, with a reason, is a rule of the hardware: a program that breaks it is wrong. `assume` limits what the spec describes: nothing is known about a program that goes beyond it.

Merlin runs the function once per case and keeps plain data, so checkers and generated repositories never call target code.

Older flat Python module paths resolve through [_compat/](_compat/). Those modules re-export the canonical functions and classes so existing OOT consumers can use the reorganized package.
