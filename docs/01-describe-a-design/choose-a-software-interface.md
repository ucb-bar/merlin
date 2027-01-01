# Choose a software interface

## Register machines

Use `LaneArchitecture` for one **register engine**. Declare the address
registers, lane family, storage width and arithmetic. Merlin binds the
equations to instructions and derives the register views. `feedback=True`
allows a result to feed another operation on the same engine. The
[Relay example](../../tests/fixtures/designs/relay/spec/sw.py) explicitly
omits this handoff. Keep the choice visible even when several designs agree.
For SIMT, give the logical thread count and the rules a program must obey.
[Muon](../../examples/designs/muon/spec/sw.py) saves a frame even for a
uniform split. It follows the taken path first. [Vortex](../../examples/designs/vortex/spec/sw.py)
starts with the smaller group and takes scalar arguments from the last active thread.

```python
return Lanes.simt(
    WORDS, threads=cfg.threads, lanes=cfg.lanes, warps=cfg.warps,
    shared=SharedPool(cfg.shared_bytes, alignment=cfg.shared_alignment),
    divergence_stack=cfg.stack_depth, first_path="smaller", leader="last",
    predicate_bit=0, fallback=True, feedback=True,
    barriers=cfg.barrier_slots, participants=cfg.warps, barrier_scope="core",
)
```

The active mask covers `threads` positions. A smaller `lanes` value divides
the warp into packets. Packet count alone gives no issue or completion time.

Here is the [RVV](../../examples/designs/rvv/spec/sw.py) declaration.

```python
class RvvSoftware(LaneArchitecture[RvvConfig, RvvISA]):
    name = "rvv"
    unresolved = ("Register banking depends on the system. Completion timing remains open.",)
    port = DirectPort(registers="host")

    def lanes(self) -> Lanes:
        cfg = self.cfg
        words = RvvMath.lanes(vl=cfg.vl, sew=cfg.sew)
        return Lanes("vector", RVV, bits=cfg.sew, words=words, feedback=True, prefix="vector_")
```

[Vortex](../../examples/designs/vortex/spec/sw.py) uses the same form.
Its warp specifies the active thread mask, path order, shared memory
and warp limits. [Muon](../../examples/designs/muon/spec/sw.py) adds
floating operations that share registers with the integer instructions.
For a different register organization, `RegisterArchitecture` keeps the
same port and accepts separate storage, compute and dataflow methods.

## Packet queues

The [ISA](../../examples/designs/vta/spec/isa.py) says where each packet
goes. A load can use different queues depending on the memory selector.

```python
load.read("LOAD", "input", select=encoding.inputs, layout="padded"),
compute.read("LOAD", "microcode", select=encoding.microcode, layout="linear"),
compute.execute("GEMM"),
compute.execute("ALU"),
```

`PacketArchitecture` takes the execution queue from the routes. When
several queues execute instructions, describe their paths in `dataflow()`.
The [software view](../../examples/designs/vta/spec/sw.py) binds local
storage and the equations to the packet fields. The loop order matters.
For each outer iteration and then each inner iteration, visit micro-ops
from `begin` up to but excluding `end`. Each source address is
`uop.src + outer * src_outer + inner * src_inner`. A later micro-op
can read an earlier result. An immediate replaces the value of the source
operand, but the device still reads the source row.

## Devices with explicit transfers or execution rules

Use `Architecture` for a device with a mover, a separate issue protocol or
a custom interface. Declare storage, compute, transfers, execution
and the interface in that order. For a single engine, give its name once
after `unresolved`. A standalone `SystolicArchitecture` defaults to `"array"`. If multiple
units exchange results, declare their [paths](declare-engines-and-paths.md) in `dataflow()`
after `compute()`. Put controller details last.

Next → [Bind an array to its instructions](bind-an-array-to-its-instructions.md)
