# Declare instructions

Keep the mnemonic beside its equation or state update. Put bits in `isa_encoding.py`.

[Atlas](../../examples/designs/atlas/spec/isa.py) uses `@family` methods that receive
the encoding. Independent equations can live in nested classes.
[Vortex](../../examples/designs/vortex/spec/isa.py) uses `groups()` to specialize
its equations for the configured warp count.

## A command

[Gemmini’s MVOUT](../../examples/designs/gemmini/spec/isa.py) uses the last configured store pitch.

```python
@command.instruction()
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

Both commands call `multiply`. Only `COMPUTE_PRELOADED` reads new weights.

```python
command.latch(op.PRELOAD, "Name the weights to load and the rows that receive the next product.",
              then=(op.COMPUTE_PRELOADED, op.COMPUTE_ACCUMULATE))
mode = last.execute
mesh = Tile("mesh")
weights = Local("preload", last.preload)
destination = Local("destination", last.preload)

def multiply(a: Local, b: Local) -> None:
    assume(op.rocc.local.absent(b))
    assume(not a.is_accumulator)
    assume(destination.is_accumulator and not op.rocc.local.absent(destination))
    A = a.tile(stride=mode.a_stride, transposed=mode.transpose_a)
    C = destination.tile(stride=mode.c_stride)
    C[:] = A @ mesh

@command.instruction(name="compute")
def COMPUTE_PRELOADED(a: Local, b: Local) -> None:
    "Load the weights PRELOAD named into the mesh, then multiply by them."
    assume(not weights.is_accumulator)
    mesh[:] = weights.tile(transposed=mode.transpose_b)
    multiply(a, b)

@command.instruction()
def COMPUTE_ACCUMULATE(a: Local, b: Local) -> None:
    "Multiply by the weights that are already in the mesh."
    assume(op.rocc.local.absent(weights))
    multiply(a, b)
```

The [MX product](../../examples/designs/mx_gemmini/spec/isa.py) also names
the scale indices. The destination selects I and J. The weights select K.

```python
A = a.tile()
C = destination.accumulator(stride=mode.c_stride)
i, j, k = destination.tile_i, destination.tile_j, weights.tile_k
C[:] = nums.dot(A, mesh, scales=(i, j, k))
```

## Several commands, one behavior

The three Gemmini loads use the same **move_in** rule with different configuration banks.

```python
@command.variants(op.MVIN, op.MVIN2, op.MVIN3, bank=last.load, name="move_in")
def move_in(host: Host, destination: Local) -> None:
```

The mnemonics select banks 0, 1 and 2 respectively. Both encodings decode
`MVIN2` first. Gemmini puts `MVIN3` before `MVOUT`. MX puts it after.
The optional `name` preserves the shared payload name.

## Configuration

Each method names one encoding layout. Merlin generates the AOT operation
`gemmini_isa.config_execute` from `CONFIG.execute`.
`cmd` reads the issuing command. A full update latches every field.
A partial update preserves the other fields and their writers.

```python
class CONFIG(Payload):
    def execute(cmd: Payload) -> None:
        "Set dataflow, transpose, shifts and row strides."
        if cmd.strides_only:
            operands.update_only(cmd.a_stride, cmd.c_stride)
        else:
            assume(cmd.dataflow == WEIGHTS_STAY)
            assume(not (cmd.transpose_a and cmd.transpose_b))
```

## Effects at issue

Attach issue effects through `self.issue`. The Atlas design declares a
channel wait in [`isa.py`](../../examples/designs/atlas/spec/isa.py).

```python
self.dma = self.issue.wait(
    DMA_WAIT_ANY, encoding.transfer.selectors, channel=encoding.channel.name,
    ring_slots=self.configuration.dma_channels, initial={"DMA_CONFIG_ANY.host_base_register": 0},
)
```

The wait completes every earlier load and store on its channel.

Keep the mnemonic visible even when software cannot use the command. MX-Gemmini fixes the scale format.

```python
MX_SCALE_FMT = disabled("Scales use fixed E8M0.", effect="Select scale codecs.")
```

Give the reason first. The optional `effect` describes the operation.

`UNRESOLVED` at the end of the file names what the ISA does not settle.

Next → [Declare vector instructions](declare-vector-instructions.md)
