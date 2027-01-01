# Describe a system

A system binds engines to cores, names shared hardware and identifies the
backend for each role. A child can keep the parent's instruction catalog
and specialize only its geometry. The first selection needs an explicit
active length, element width and **register width**. A component with multiple
scalable engines also needs the engine name.

[Saturn](../../examples/designs/saturn/spec/sys.py) selects one active slice
and describes two implementations.

```python
from merlin.contracts.hardware.components import Core, System

PARENT = "rvv"

def systems(parent: System) -> tuple[System, ...]:
    vector = parent.component("vector")
    comparison = vector.vector_mode(register_bits=512, element_bits=8, active=8)
    ee290 = comparison.vector_mode(register_bits=256, dlen=128, interleaved_banks=4)
    return (
        parent.derive("saturn", cores=(Core("vector", (comparison,)),)),
        parent.derive("saturn_ee290", cores=(Core("vector", (ee290,)),)),
    )
```

EE290 stripes consecutive datapath words across four banks. The two
halves of register 0 occupy banks 0 and 1. Register 1 occupies banks 2
and 3, and register 2 starts the next row in bank 0. This describes the
storage layout. Arbitration and latency are separate hardware facts.

[Iris](../../examples/designs/iris/spec/sys.py) inherits the active slice.
Its compute and DMA harts share VLEN but have different datapath widths.

```python
vector = parent.component("vector")
compute = vector.vector_mode(register_bits=256, dlen=128)
dma = compute.vector_mode(dlen=256)
```

[Kodiak](../../examples/designs/kodiak/spec/sys.py) keeps the 512-bit
comparison profile's register width.

```python
vector = parent.component("vector").vector_mode(dlen=256)
```

Omitting `dlen` preserves the parent’s datapath width. Pass `dlen=None`
to leave it unspecified. Each selection makes a new component. The parent and its other children
keep their original modes. Physical execution still needs its own evidence.

Each hardware role needs exactly one backend. A design that exposes itself takes `systems(design: Design)` instead, as [`rvv/spec/sys.py`](../../examples/designs/rvv/spec/sys.py) does. A keyword-only `Design` parameter names a sibling design whose commands the system forwards, as in [`radiance/spec/sys.py`](../../examples/designs/radiance/spec/sys.py).

Inspect the assembled profile with these commands.

```sh
merlin design system examples/designs/saturn/spec
merlin design system examples/designs/radiance/spec --qualify
```

The report lists source digests, the bindings of each core and the compiler repositories the system needs. `--qualify` also replays the declared equations on the CPU, and `--oot TARGET=PATH` checks the [manifest](../07-out-of-tree-compilers/README.md) of a repository against its role.

Test generation for a system-only directory uses the six component views of its parent.

Next → [Check memory fit and schedule feasibility](check-memory-fit-and-schedule-feasibility.md)
