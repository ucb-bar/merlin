# Declare vector instructions

## A lane equation

The [RVV catalog](../../examples/designs/rvv/spec/isa.py) takes its register
operands from [the encoding](../../examples/designs/rvv/spec/isa_encoding.py).
These lines come from its integer family.

```python
class Arithmetic:
    VADD_VV   = vd.write(vs2 + vs1)
    VSUB_VV   = vd.write(vs2 - vs1)
    VMINU_VV  = vd.write(vs2.minimum(vs1, signed=False))
    VMIN_VV   = vd.write(vs2.minimum(vs1, signed=True))
    VMAXU_VV  = vd.write(vs2.maximum(vs1, signed=False))
    VMAX_VV   = vd.write(vs2.maximum(vs1, signed=True))
```

The left operand of subtraction is `vs2`. The arithmetic table shares one `bypass=vm`
across integer, reduction, floating, **multiply** and extension layouts. Merlin checks the
destination and source order against the word layout. Every selector needs
an equation.

A reduction also identifies its seed. For example, `VREDSUM_VS` folds active
elements of `vs2` into the scalar in `vs1[0]`.

```python
VREDSUM_VS  = vd.write(vs2.fold(WordOp.ADD, seed=vs1))
```

## Vector configuration and transfers

The first operand receives the selected length. Only `VSETIVLI` has an
immediate length request. The two inline vector types occupy different
numbers of bits in the word.

```python
class Configuration:
    VSETIVLI = set_length(rd, avl, vtype10)
    VSETVLI  = set_length(rd, rs1, vtype11)
    VSETVL   = set_length(rd, rs1, rs2)
```

Each **load and store** pair moves records starting at `rs1`. For packed and
strided records, 32 is the field width in bits. Ordered indexing uses
32-bit unsigned offsets and reads the field width from `vtype`.

```python
VLE32,VSE32    = records(32)
VLSE32,   VSSE32   = records(32, stride=rs2)
VLOXEI32, VSOXEI32 = records(32, offsets=vs2)
```

The scalar stride is measured in bytes. With two 32-bit fields and a
stride of 12, each record occupies eight bytes followed by a four-byte gap.
A negative stride walks backwards. Replay rejects overlapping strided
stores because there is no defined last writer. An ordered scatter can
write the same address several times in lane order.

[Vortex](../../examples/designs/vortex/spec/isa.py) uses the same convention for
memory operations. The type on each load determines the extension rule.
The store displacement comes from a different field.

```python
load_address = rs1 + imm
store_address = rs1 + offset

class Memory:
    LB  = rd.write(memory.load(load_address, I8))
    LH  = rd.write(memory.load(load_address, I16))
    LW  = rd.write(memory.load(load_address, I32))
    LBU = rd.write(memory.load(load_address, U8))
    LHU = rd.write(memory.load(load_address, U16))

    SB = memory.store(store_address, rs2, I8)
    SH = memory.store(store_address, rs2, I16)
    SW = memory.store(store_address, rs2, I32)

    FENCE = memory_order()
```

The fence reads the ordering masks in the encoded word.
[Muon](../../examples/designs/muon/spec/isa.py) has three fixed fence forms.
Each declaration names the effect of its word.

```python
class Fences:
    FENCE_RW     = sweep
    FENCE_I      = replace(sweep, invalidate_fetch=True)
    FENCE_SHARED = LaneFence(("shared",))
```

Next → [Declare tile instructions](declare-tile-instructions.md)
