# Declare tile instructions

A mnemonic names an instruction. The expression on its right describes what
software observes. The [encoding](declare-instruction-encodings.md) supplies the
bits and operand order. Merlin joins the two by name when it
[generates the machine dialect](load-and-export-a-design.md#from-a-mnemonic-to-an-operation).

## A resident accumulator

[Atlas](../../examples/designs/atlas/spec/isa_encoding.py) places the destination
between the sources. The second instruction reads the old accumulator too.

```python
VMATMUL     = (5, activation, write_acc, weight),
VMATMUL_ACC = (6, activation, accumulators.update(7), weight),
```

[The equations](../../examples/designs/atlas/spec/isa.py) use the same mnemonics.

```python
VMATMUL     = C.write(A @ B)
VMATMUL_ACC = C.write(C + A @ B)
```

The table gives `engine=engines`, so every row exists once per engine.
Bit 25 selects `atlas_isa.vmatmul_acc_mxu0` or `atlas_isa.vmatmul_acc_mxu1`.
The two engines share register roles. Their [rounding rules](declare-mixed-precision.md) differ.

The [software mapping](../../examples/designs/atlas/spec/sw.py) takes weight
orientation from `B = resident.T`. Moving a tile into the weight file loads weights.
Moving one into the accumulator seeds the sum. Moving the sum back reads it out.
A conversion can change bits and needs a numerical rule.

## One equation per operation

Atlas has a separate word for each operation. `VSUB_BF16` becomes
`atlas_isa.vsub_bf16`.

```python
VADD_BF16 = dst.write(lhs + rhs)
VSUB_BF16 = dst.write(lhs - rhs)
VMUL_BF16 = dst.write(lhs * rhs)
```

[MX-Gemmini](../../examples/designs/mx_gemmini/spec/isa.py) has one instruction,
`mx_gemmini_isa.vpu_exec`. The low four bits of `rs2` select the arithmetic.

```python
VPU_OPS = bits("op", 3, 0).select(
    ADD=0, SUB=1, MUL=2, ADDS=3, MULS=4,
    EXP=5, RCP=6, RSQRT=7,
    RMAX=8, RSUM=9, RAMAX=10, MAX=11,
    EXPSUB=12, EXPSUM=13,
)
```

The [VPU equations](../../examples/designs/mx_gemmini/spec/isa.py) distinguish
a second row read from a literal. Both designs use `VPU.ops` from `nums.py`.

```python
ADD = dst.write(lhs + rhs)
SUB = dst.write(lhs - rhs)
MUL = dst.write(lhs * rhs)
MAX = dst.write(ops.maximum(lhs, rhs))

ADDS = dst.write(lhs + immediate)
MULS = dst.write(lhs * immediate)
```

Use a loop when each input has its own condition.

```python
selected = operands.select_tile(isa_encoding.VPU_OPS, self.VPU_EXEC, numerics=ops)
for source in selected.sources:
    assume(operands.forward_rows(source, selected.destination, capacity=spad.rows))
```

`ADD` checks two scratchpad ranges. `ADDS` checks one. This loop specifies
which ranges must be safe. It says nothing about how many physical lanes execute.

The [software profile](../../examples/designs/mx_gemmini/spec/sw.py) admits
two operations for the scalar mapping.

```python
vpu_scalar = MxGemminiISA.VPU_EXEC.ADDS, MxGemminiISA.VPU_EXEC.MULS
```

The mnemonic identifies the work. Check [the rounding rule](declare-elementwise-mappings.md#lane-operations)
to predict the bits. For 1 + 3/512, Atlas truncates to BF16 `0x3f80`. MX
rounds to nearest even and returns `0x3f81`.

## A fused operation

[MX arithmetic](../../examples/designs/mx_gemmini/spec/nums.py) defines the
rounded difference followed by a table lookup.

```python
exp_sub = LaneSequence("subtract", then="exp")
```

Codes 12 and 13 have arithmetic references, but their result routing is not
described. The equations say so. A named selector with neither an equation nor
a reason is an error. Codes 14 and 15 are reserved.

```python
EXPSUB = disabled("The fused result routing is not described.")
```

## Legal and described programs

In [Gemmini](../../examples/designs/gemmini/spec/isa.py) an `assert` rules out a
hardware error. A widening zero load reports more bytes than its consumer
expects. An `assume` bounds what the spec can explain. For example, the
load model covers at most one pixel repeat.

Next → [Declare a sequencer](declare-a-sequencer.md)
