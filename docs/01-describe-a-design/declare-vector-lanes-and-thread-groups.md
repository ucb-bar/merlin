# Declare vector lanes and thread groups

After this page you can say how an engine executes one instruction: on a fixed row of elements, on a scalable vector register or on a group of threads.

Start with the operation in `nums.py`. Then decide what one instruction controls and what the hardware guarantees about its execution. You attach the answer to an [engine](declare-engines-and-paths.md) with `.on(...)`, in `dataflow()` of `sw.py`.

| Question | Declaration | What Merlin derives |
|---|---|---|
| Which modes share one product engine? | `Matrix("systolic", stationary="rhs").engine("array", *modes)` | Input and result shapes for each mode, with one engine identity |
| Does an instruction work on a fixed row? | `Vector(elements=32)` | One active bit per element |
| Does the vector length depend on the register mode? | `ScalableVector(registers=32)` | Capacity and group bounds, once an instance supplies a mode |
| Does an instruction run on a group of threads? | `Warp(32)` | A group of 32 threads, branch order unspecified |
| How many lanes does the datapath have? | `simd=SIMD(8)` | Physical groups of the logical mask |
| Do branches inside the group reconverge? | `Warp(32, stack_depth=4, first="smaller")` | Nested split and join checks for that policy |

The sizes are illustrations. Take them from one hardware build, and leave `simd` out while the datapath width depends on a mode you have not fixed. A row of elements and a group of threads can share one physical SIMD width:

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

A scalable vector has no capacity until a **register width** and an element width are chosen:

```python
vector = ScalableVector(registers=32)
mode = vector.mode(register_bits=256, element_bits=8, group=1)
assert mode.capacity == 32
assert mode.activity(5, start=1, predicate=0b10111).active == 0b10110
```

`group` is a whole number of registers or a unit fraction. A [system](describe-a-system.md) binds the mode by engine name, with `vector_mode` or `Component.bind(..., modes={"vector": mode})`. Two modes of equal capacity are still different modes: [`test_execution_families.py`](../../tests/unit/contracts/test_execution_families.py) compares element width and group separately. Whether a build implements a given group ratio is a question for its ISA, not for this arithmetic.

`Activity.agnostic` marks the elements whose value depends on the tail or mask policy. Check them against that policy. They are not a prediction of data.

## Probe the lanes

Use **`--qualify`** to probe the lanes of a selected vector mode at lengths zero, one, capacity minus one and capacity. For example, inspect Kodiak's first compute core at length one.

```sh
$ merlin design system examples/designs/kodiak/spec --qualify | jq -c '.systems.kodiak.qualification.components["compute0/vector"].lanes.vector.cases[1] | {case, active, simd_groups}'
{"case":"length_1","active":"0x1","simd_groups":["0x1","0x0"]}
```

An empty SIMD group keeps its position in the list. The probes describe which elements take part and say nothing about arithmetic, cycles, issue rate or overlap. The probe suite records the same under `parallelism.lane_probes` in `operations.json`, or asks for a mode when none is bound.

Next: [Declare lane arithmetic and mask updates](declare-lane-arithmetic-and-mask-updates.md)
