# Describe a system

After this page you can say which core of a chip carries which engine, and which compiler serves each.

A system binds instances of a design to cores, names shared hardware and records which compiler owns each role. It lives in `spec/sys.py`, beside the six files or alone in a directory that inherits from another design.

This is all of [`saturn/spec/sys.py`](../../examples/designs/saturn/spec/sys.py) apart from its docstring:

```python
PARENT = "rvv"

def systems(parent: System) -> tuple[System, ...]:
    vector = parent.component("vector")
    comparison = vector.vector_mode("vector", register_bits=512, element_bits=8, active=8)
    ee290 = vector.vector_mode("vector", register_bits=256, dlen=128, element_bits=8, active=8)
    return (
        parent.derive("saturn", cores=(Core("vector", (comparison,)),)),
        parent.derive("saturn_ee290", cores=(Core("vector", (ee290,)),)),
    )
```

`derive` keeps the commands and equations of `PARENT` and changes only the geometry, here two vector widths.

Each hardware role needs exactly one backend. A design that exposes itself takes `systems(design: Design)` instead, as [`rvv/spec/sys.py`](../../examples/designs/rvv/spec/sys.py) does. A keyword-only `Design` parameter names a sibling design whose commands the system forwards, as in [`radiance/spec/sys.py`](../../examples/designs/radiance/spec/sys.py).

Print the compiled profile to check what you wrote:

```sh
merlin design system examples/designs/saturn/spec
merlin design system examples/designs/radiance/spec --qualify
```

The report lists source digests, the bindings of each core and the compiler repositories the system needs. `--qualify` also replays the declared equations on the CPU, and `--oot TARGET=PATH` checks the [manifest](../07-out-of-tree-compilers/README.md) of a repository against its role.

A `sys.py`-only directory is not a design: test generation still needs the six files of the parent.

## Compare two systems

`target.compare(source)` lists, for each role on each core of `target`, what a compiler written for `source` has to revisit. If a role depends on another role, the comparison requires both on the same core.

Two components count as the same implementation when a digest of their configuration, ISA, numerics and software agrees. `app.py` is left out, so new application examples change nothing. The digest covers what a design declares. Behavior a design omits is invisible to it.

`System.candidates(equation)` names the cores that hold the arithmetic you ask for. It says nothing about routing, instruction coverage or compiled execution.

Next: [Check memory fit and schedule feasibility](check-memory-fit-and-schedule-feasibility.md)
