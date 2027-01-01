# Declare vector lanes and thread groups

## What does one instruction do?

In [RVV](../../examples/designs/rvv/spec/isa.py) the equation
`VSUB_VV = vd.write(vs2 - vs1)` applies to each active element.
The same equation can run on datapaths of different widths.

Use a [loop](declare-mixed-precision.md) when each step consumes a previous
result. MX rounds the running sum at each step. Reordering the terms can
change what software reads.

| Question | Declaration | What Merlin derives |
|---|---|---|
| Which modes share one product engine? | `Matrix("systolic", stationary="rhs").engine("array", *modes)` | Input and result shapes for each mode, with one engine identity |
| Does an instruction work on a fixed row? | `Vector(elements=32)` | One active bit per element |
| Does the vector length depend on the register mode? | `ScalableVector(registers=32)` | Capacity and group bounds, once an instance supplies a mode |
| Does an instruction run on a group of threads? | `Warp(32)` | A group of 32 threads, branch order unspecified |
| How many lanes does the datapath have? | `simd=SIMD(8)` | Physical groups of the logical mask |
| Do branches inside the group reconverge? | `Warp(32, stack_depth=4, first="smaller")` | Nested split and join checks for that policy |

Bind the [engine](declare-engines-and-paths.md) in `sw.py`.
Give a physical SIMD width only when the selected build fixes it.
Here a row and a warp each have 32 logical elements.

```python
from merlin.contracts.dataflow import Engine, dataflow
from merlin.contracts.hardware.divergence import Warp
from merlin.contracts.hardware.lanes import SIMD, ScalableVector, Vector

row = Engine("row", ("activate",)).on(Vector(32, simd=SIMD(16)))
threads = Engine("threads", ("transform",)).on(Warp(32, simd=SIMD(8)))
flow = dataflow(row, threads)
```

Two engines side by side imply no handoff. Use `.feeds()` only for a physical route. `VectorUnit.lanes` already takes the row width from its mappings and accepts the same optional `simd`.

## Select a mode of a scalable vector

Capacity depends on register width, element width and group size.

```python
vector = ScalableVector(registers=32)
mode = vector.mode(register_bits=256, element_bits=8, group=1)
assert mode.capacity == 32
assert mode.activity(5, start=1, predicate=0b10111).active == 0b10110
```

`group` is a whole number of registers or a unit fraction allowed by the ISA.
A [system](describe-a-system.md) binds the mode to an engine. Two modes can
have equal capacity and different element widths or groups.

`Activity.agnostic` marks elements governed by the tail or mask policy.

## Probe the lanes

Use **`--qualify`** to probe the lanes of a selected vector mode at lengths zero, one, capacity minus one and capacity. For example, inspect Kodiak's first compute core at length one.

```sh
$ merlin design system examples/designs/kodiak/spec --qualify | jq -c '.systems.kodiak.qualification.components["compute0/vector"].lanes.vector.cases[1] | {case, active, simd_groups}'
{"case":"length_1","active":"0x1","simd_groups":["0x1","0x0"]}
```

Empty groups keep their positions. The probe checks participation.
Use a timing model to estimate cycles.

Next → [Declare lane arithmetic and mask updates](declare-lane-arithmetic-and-mask-updates.md)
