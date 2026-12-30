# Declare instructions

Write each instruction where a reader can see its operands and effect together.
Use a lane equation for a register operation and a body for a command that
moves data, changes state or depends on earlier configuration. Keep the
architectural mnemonic at the declaration. Put bit positions in **`isa_encoding.py`**.

## A command

The [Gemmini catalog](../../examples/designs/gemmini/spec/isa.py) gives the
function the mnemonic from the encoding. The host pointer takes its row
pitch from the most recent store configuration.

```python
@command.instruction(tiles)
def MVOUT(host: Annotated[Host, last.store], source: Local) -> None:
    "Store local rows to host. The accumulator holds wider numbers, which are scaled unless the full ones are asked for."
    host[:] = source
```

The two compute commands share a **multiply**. Only the first reads a new
weight tile. The retained state and stride are visible at the point of use.

```python
def multiply(a: Scratchpad, b: Local) -> None:
    assume(b.absent)
    lhs = a.tile(stride=last.execute.a_stride, transposed=last.execute.transpose_a)
    sums.tile(stride=last.execute.c_stride)[:] = lhs @ mesh

@command.instruction(tiles, name="compute")
def COMPUTE_PRELOADED(a: Scratchpad, b: Local) -> None:
    "Load the weights PRELOAD named into the mesh, then multiply by them."
    mesh[:] = weights.tile(transposed=last.execute.transpose_b)
    multiply(a, b)

@command.instruction(tiles)
def COMPUTE_ACCUMULATE(a: Scratchpad, b: Local) -> None:
    "Multiply by the weights that are already in the mesh."
    assume(weights.absent)
    multiply(a, b)
```

The [MX product](../../examples/designs/mx_gemmini/spec/isa.py) also names
the scale indices. The destination selects I and J. The weights select K.

```python
scales = result.tile_i, result.tile_j, weights.tile_k
sums[:] = block_dot(a.tile(), mesh, scales=scales)
```

## Several commands, one behavior

The three Gemmini loads use the same **transfer** rule with different configuration banks.

```python
        @command.variants(
            (tiles.MVIN2, last.load[1]),
            (tiles.MVIN, last.load[0]),
            (tiles.MVIN3, last.load[2]),
        )
        def move_in(host: Host, destination: Local) -> None:
```

Decode order would give `MVIN2` the wrong bank, so the pairing is written out.

## A write that changes part of a setting

```python
            if strides_only:
                update_only(a_stride, c_stride)
```

With the flag set, only those two fields change. Every other field keeps its value and its writer, which matters when a tool asks whether two writes can be reordered.

## Effects at issue

Attach issue effects through `self.issue`. The Atlas design declares a
channel wait in [`isa.py`](../../examples/designs/atlas/spec/isa.py).

```python
self.issue.controller("DMA_WAIT_ANY", wait(
    ["DMA_LOAD_ANY", "DMA_STORE_ANY"], channel="channel",
    initial={"DMA_CONFIG_ANY.host_base_register": 0},
))
```

The wait completes every earlier load and store on its channel.

Keep a command the build lacks in the catalog with `availability="disabled"`, so its encoding stays recognized. `UNRESOLVED` at the end of the file names what the ISA does not settle.

Next → [Declare vector instructions](declare-vector-instructions.md)
