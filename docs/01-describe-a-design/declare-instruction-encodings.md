# Declare instruction encodings

After this page you can write `isa_encoding.py`: the fields that select a command and carry its operands.

The encoding class holds layouts only. What a command does goes in `isa.py`. The snippets come from the bundled Gemmini design, a RoCC accelerator whose operands travel in two source registers: [`isa_encoding.py`](../../examples/designs/gemmini/spec/isa_encoding.py). A `...` marks omitted text.

## Commands

A `Command` starts with its selector value, and its attribute name is the command name.

```python
    rocc = word(ROCC_OPCODE, xlen=XLEN)

        load = SourceRegisters(rs1=host, rs2=prefixed("destination", move))
        MVIN2 = Command(1, load, rtl="LOAD2_CMD")
        MVIN = Command(2, load, rtl="LOAD_CMD")
        MVOUT = Command(3, rs1=host, rs2=prefixed("source", move), rtl="STORE_CMD")
```

`rtl=` records how the decoder spells the command. Put that alias here and nowhere else.

## Fields

`bits(name, high, low)` includes both ends. An `OperandField` adds a limit.

```python
        address = (
            bits("row", ROW_BITS - 1, 0),
            bits("garbage", ROW_BITS),
            bits("accumulate", 30),
            bits("is_accumulator", 31),
        )
        rows = OperandField("rows", offset=48, width=COUNT_BITS, maximum=cfg.mesh_dim)
```

`maximum=cfg.mesh_dim` ties the limit to the configuration.

## One command with several layouts

When a payload field chooses the layout, declare each case with `SourceRegisters.selected`.

```python
    class Config:
        selector = bits("config_type", 1, 0)
        load = SourceRegisters.selected(
            selector, 1,
            rs1=(bits("shrink", 2), bits("state", 4, 3, maximum=2), ...),
            rs2=whole("host_stride_bytes"),
        )
```

Each case becomes a form of `CONFIG` with its own behavior in `isa.py`.

## Bits nobody names

Bits you leave out are reserved as zero. If the hardware ignores some bits, say so. The Gemmini catalog in `isa.py` does it for the address that means "no tile" (shortened):

```python
    padding = Padding(all_ones={("PRELOAD", "preload", "rs1"): 0xFFFFFFFF, ...})
```

A design with direct register operands uses `RV32I.custom` and `Commands.by`, as in [a design with one transfer](example-design-with-one-transfer.md#isa_encodingpy).

Next: [Declare instructions](declare-instructions.md)
