# Choose a software interface

## Register machines

Use `LaneArchitecture` for one **register engine**. Declare the address
registers, lane family, storage width and arithmetic. Merlin binds the
equations to instructions and derives the register views. `feedback=True`
allows a result to feed another operation on the same engine. The
[Relay example](../../tests/fixtures/designs/relay/spec/sw.py) explicitly
omits this handoff. Keep the choice visible even when several designs agree.
On Muon and Vortex, `Lanes.threads` takes the word size from the
arithmetic and the thread count from the warp. The active mask can
select a subset.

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

When a packet pipeline controls both DMA and issue, declare its routes
and queue depths in [the ISA](../../examples/designs/vta/spec/isa.py).
The [software view](../../examples/designs/vta/spec/sw.py) supplies storage
and compute. `PacketArchitecture` reads the pipeline directly.

```python
class VtaSoftware(PacketArchitecture[VtaConfig, VtaISA]):
    name = "vta"
    unresolved = ("Global DMA visibility, pipeline overlap and completion timing require execution evidence.",)
    engine = "compute"
```

## Devices with explicit transfers or execution rules

Use `Architecture` for a device with a mover, a separate issue protocol or
a custom interface. Declare storage, compute, transfers, execution
and the interface in that order. For a single engine, give its name once
after `unresolved`. Both matrix designs use `engine = "array"`. If multiple
units exchange results, declare their [paths](declare-engines-and-paths.md) in `dataflow()`
after `compute()`. Put controller details last.

Next → [Bind an array to its instructions](bind-an-array-to-its-instructions.md)
