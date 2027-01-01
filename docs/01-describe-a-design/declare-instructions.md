# Declare instructions

Write each instruction where a reader can see its operands and effect together.
Use a lane equation for a register operation and a body for a command that
moves data, changes state or depends on earlier configuration. Keep the
architectural mnemonic at the declaration. Put bit positions in **`isa_encoding.py`**.

## A command

The [Gemmini catalog](../../examples/designs/gemmini/spec/isa.py) gives the
function the mnemonic from the encoding. The host pointer takes its row
pitch from the most recent store configuration. The first branch of
`MVOUT` copies scratchpad rows and full-width accumulator rows directly.

```python
@command.instruction(tiles)
def MVOUT(host: Annotated[Host, last.store], source: Local) -> None:
    "Store local rows to host. The accumulator holds wider numbers, which are scaled unless the full ones are asked for."
    store = host.setting
    source.check_store(store)
    rows = source.tile(block_stride=cfg.mesh_dim)
    if source.read_full or not source.is_accumulator:
        host[:] = rows
        return
```

Narrow accumulator stores continue through rescaling and optional pooling.

The two compute commands share a **multiply**. Only the first reads a new
weight tile. The retained state and stride are visible at the point of use.

```python
mode = last.execute
mesh = Tile("mesh")
weights = Local("preload", last.preload)
sums = Local("destination", last.preload)

def multiply(a: Local, b: Local) -> None:
    assume(LOCAL.absent(b))
    assume(not a.is_accumulator)
    assume(sums.is_accumulator and not LOCAL.absent(sums))
    lhs = a.tile(stride=mode.a_stride, transposed=mode.transpose_a)
    sums.tile(stride=mode.c_stride)[:] = lhs @ mesh

@command.instruction(tiles, name="compute")
def COMPUTE_PRELOADED(a: Local, b: Local) -> None:
    "Load the weights PRELOAD named into the mesh, then multiply by them."
    assume(not weights.is_accumulator)
    mesh[:] = weights.tile(transposed=mode.transpose_b)
    multiply(a, b)

@command.instruction(tiles)
def COMPUTE_ACCUMULATE(a: Local, b: Local) -> None:
    "Multiply by the weights that are already in the mesh."
    assume(LOCAL.absent(weights))
    multiply(a, b)
```

The [MX product](../../examples/designs/mx_gemmini/spec/isa.py) also names
the scale indices. The destination selects I and J. The weights select K.

```python
scales = result.tile_i, result.tile_j, weights.tile_k
sums[:] = block_dot(a.tile(), mesh, scales=scales)
```

## Several commands, one behavior

The three Gemmini loads use the same **move_in** rule with different configuration banks.

```python
        @command.variants((tiles.MVIN2, last.load[1]), (tiles.MVIN, last.load[0]), (tiles.MVIN3, last.load[2]))
        def move_in(host: Host, destination: Local) -> None:
```

Decode order would give `MVIN2` the wrong bank, so the pairing is written out.

## A write that changes part of a setting

```python
            if strides_only:
                operands.update_only(a_stride, c_stride)
```

With the flag set, only those two fields change. Every other field keeps its value and its writer, which matters when a tool asks whether two writes can be reordered.

## Effects at issue

Attach issue effects through `self.issue`. The Atlas design declares a
channel wait in [`isa.py`](../../examples/designs/atlas/spec/isa.py).

```python
self.issue.controller(DMA_WAIT_ANY.name, wait(
    list(encoding.transfer.selectors), channel=encoding.channel.name, ring_slots=self.configuration.dma_channels,
    initial={"DMA_CONFIG_ANY.host_base_register": 0},
))
```

The wait completes every earlier load and store on its channel.

Keep a command the build lacks in the catalog with `availability="disabled"`, so its encoding stays recognized. `UNRESOLVED` at the end of the file names what the ISA does not settle.

Next → [Declare vector instructions](declare-vector-instructions.md)
