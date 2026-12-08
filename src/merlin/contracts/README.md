# Design contracts

Start with `from merlin.contracts import load_design`. The [reader](io.py) loads declarative compiler views from the design directory or its `public/` subdirectory. [Design](model.py) validates their cross-references. Reading a design requires only the Python standard library.

Follow [fusion and dispatch discovery, numerical recipe selection, and OOT capture](../../../docs/fusion-dispatch-quantization.md) from a PyTorch test through workload placement.

| If you are changing… | Open |
|---|---|
| Scalar math, equivalence, accumulator exits, or quantization | [numerics/](numerics/) · [Grid inference](numerics/formats.py) · [Frontend recipes](numerics/recipes.py) · [Quantization witnesses](numerics/proof.py) |
| Instruction encoding, issue restrictions, or register and stream rules | [isa/](isa/) · [Encoding and payloads](isa/encoding.py) · [Compiler policy](isa/policy.py) |
| Hardware traits or the agreement between a design and CIRCT evidence | [hardware/](hardware/) · [Trait derivation](hardware/traits.py) · [Hardware facts](hardware/facts.py) |
| The machine or virtual-tile dialect generated for an OOT backend | [dialects/](dialects/) · [Machine dialect](dialects/machine.py) · [Virtual tile dialect](dialects/virtual.py) |

Run `python -m merlin.contracts inspect examples/designs/atlas/spec` from the checkout to inspect an example. The [CLI](cli.py) also calls [testgen](../testgen/) for workload tests and capsules. The design format and numerical declarations are documented in the [design guide](../../../docs/design-format.md).

Older flat Python module paths resolve through [_compat/](_compat/). Those modules re-export the canonical functions and classes so existing OOT consumers can use the reorganized package.
