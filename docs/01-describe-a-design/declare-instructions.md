# Declare instructions

When Gemmini stores a tile, where does it get the distance between rows? The `MVOUT` operands identify the source tile and the host address. An earlier `CONFIG` command supplied the stride.

## A command

The body of `MVOUT` in [Gemmini’s `isa.py`](../../examples/designs/gemmini/spec/isa.py) shows both the transfer and its dependency on that earlier command.

```python
@command.behavior(tiles.MVOUT)
def mvout(host: Annotated[Host, last.store], source: Local) -> None:
    "Store local rows to host. The accumulator holds wider numbers, which are scaled unless the full ones are asked for."
    host[:] = source
```

Read the assignment from right to left. `Local.read()` selects the rows and applies any conversion. `Annotated[Host, last.store]` binds the destination to the latest store setting. `Host.tile()` takes `host_stride_bytes` from that setting.

For example, a store of three 16-byte scratchpad rows with a host stride of 64 bytes writes at offsets 0, 64 and 128. The [transfer description](declare-storage-transfers-and-timing.md#transfers) explains what happens to the gaps.

## Several commands, one behavior

Gemmini’s three load instructions share one body. Each reads a different configuration bank.

```python
@command.variants(
    (tiles.MVIN2, last.load[1]),
    (tiles.MVIN, last.load[0]),
    (tiles.MVIN3, last.load[2]),
)
def move_in(host: Host, destination: Local) -> None:
    ...
```

`MVIN2` comes first in decode order, yet reads bank 1. The explicit pairing lets Merlin follow the correct configuration even when the decoder changes priority.

## A write that changes part of a setting

Gemmini’s execution settings include two strides and transpose flags for both inputs. A stride update leaves the previous transpose choice in effect.

```python
if strides_only:
    update_only(a_stride, c_stride)
```

Each unchanged field keeps its previous writer. That dependency matters if a compiler tries to move a configuration command past a product.

## Legal and described programs

Gemmini’s full-width store has a hardware limit.

```python
assert not self.read_full or self.columns <= cfg.mesh_dim, (
    "a store of full numbers must not be wider than the mesh"
)
```

With a 16-wide array, the assertion rules out a full-width store of 17 columns. An `assume` marks the boundary of the description. For instance, Gemmini’s load equation leaves pixel repetition above one unspecified.

## Effects at issue

A command can also change what may issue next. [Atlas](../../examples/designs/atlas/spec/isa.py) uses `self.issue.controller` to make `DMA_WAIT_ANY` wait for earlier transfers on the selected channel. [Gemmini](../../examples/designs/gemmini/spec/isa.py) uses `self.issue.on` for a translation flush.

```python
self.issue.on("FLUSH", TranslationFlush(skip="skip"))
```

Bind these effects when constructing the catalog. Reserved and disabled forms keep their encodings so tools can explain why a word is unavailable. `UNRESOLVED` records the remaining gaps.

Next → [Declare a sequencer](declare-a-sequencer.md)
