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

RVV groups the four memory operations by width. A unit-stride instruction
fixes the data width. An ordered instruction fixes the width of the offsets
in `vs2` and reads the data width from `vtype`.

```python
class Memory:
    # Load, store, ordered gather and ordered scatter.
    VLE8,  VSE8,  VLOXEI8,  VSOXEI8  = transfers(8)
    VLE16, VSE16, VLOXEI16, VSOXEI16 = transfers(16)
    VLE32, VSE32, VLOXEI32, VSOXEI32 = transfers(32)
    VLE64, VSE64, VLOXEI64, VSOXEI64 = transfers(64)
```

[Vortex](../../examples/designs/vortex/spec/isa.py) uses the same convention for
memory operations. The type on each load determines the extension rule.
The store displacement comes from a different field.

```python
class Memory:
    LB  = rd.write(memory.load(rs1 + imm, I8))
    LH  = rd.write(memory.load(rs1 + imm, I16))
    LW  = rd.write(memory.load(rs1 + imm, I32))
    LBU = rd.write(memory.load(rs1 + imm, U8))
    LHU = rd.write(memory.load(rs1 + imm, U16))

    SB = memory.store(rs1 + offset, rs2, I8)
    SH = memory.store(rs1 + offset, rs2, I16)
    SW = memory.store(rs1 + offset, rs2, I32)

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
