# Declare elementwise mappings

An **elementwise mapping** binds a numerical rule to operations on
individual elements or rows. A saturating sum, a pooling window and a
lookup table each need a rule in `nums.py` and a way to issue it in
`sw.py`.

## Sums and pools

[Gemmini](../../examples/designs/gemmini/spec/nums.py) uses two
[integer operations](../../src/merlin/contracts/numerics/elementwise.py).
A sum clamps the result after adding the inputs and a constant.
A pool takes the maximum over a square window, ignoring padding.

```python
LANES = {"byte_sum": SUM, "byte_pool": MAX_POOL}
```

Both are exact on signed integers. The memory they run in must hold the sum without overflow, at least two bits wider than the operands.

## Lane operations

The identifier in `isa.py` is the instruction mnemonic. For example,
[Atlas](../../examples/designs/atlas/spec/isa.py) declares
`VADD_BF16 = dst.write(lhs + rhs)`. The plus sign selects addition.
[Its arithmetic](../../examples/designs/atlas/spec/nums.py) names that operation
`bias` and its multiply `scale`.

```python
subtract=bf16.subtract(rounding="truncate"),
scale=bf16.multiply(),
bias=bf16.add(rounding="truncate"),
```

Atlas rounds products to nearest even and truncates sums and differences.
[MX](../../examples/designs/mx_gemmini/spec/nums.py) rounds all three to
nearest even. Each `VPU` declares its BF16 defaults, table references and
exceptions together. Both use `bf16.tree_sum(FP32)` across each row. Atlas
also sums down each column with `bf16.serial_sum(FP32, initial=0, rounding="truncate")`.
Starting from positive zero matters for columns of negative zeros.

`direct_lanes` binds the operators to the declared
arithmetic. A composite has no single opcode.

`lane` names a built-in operation. One that rounds, such as add, subtract, multiply or the row sum, computes in binary32 and rounds once, so it states its rounding and the NaN word it produces. Maximum, minimum and the row maximum are exact. Atlas defines each word equation once. The function name becomes its name in the numerical contract.

```python
words = WordEquations()


@words.equation
def relu(x: Word) -> Word:
    return select(x >= BF16.sign_mask, 0, x)
```

A set sign bit selects zero. To use this equation for a lane, pass the function itself.

```python
relu=words.lane("clear_negative_bf16", relu),
```

A lane function takes a 16-bit lane and at most one tile parameter.
The expression limit is 128 distinct nodes. A broadcast reduction requires a
power-of-two width. A scalar immediate has no NaN word.

The [software view](../../examples/designs/atlas/spec/sw.py) selects the
instructions it offers. It uses the same arithmetic table as the ISA. A separate table with the same operation names and different rounding is rejected.

```python
def vector(self) -> hw.VectorUnit:
    cfg, isa = self.cfg, self.isa
    return hw.VectorUnit.lanes(
        isa, isa.vector_operations + isa.permutations,
        width=cfg.tile, rows=cfg.tile, simd=SIMD(cfg.bf16_lanes),
        arithmetic=nums.VPU.ops, equations=nums.ROW_EQUATIONS,
        internal=("exp2", "cube", "log2"), auxiliary=("transpose",),
    )
```

## Row programs

Each arithmetic step has its own rounding. In [softmax](../../src/merlin/contracts/numerics/rows.py)
the exponential feeds both the sum and the final product.

```python
r.exp = r.clamped.exp()
r.sum = r.exp.row_sum(self.zero)
r.scale = r.sum.reciprocal()
r.out = r.exp * r.scale
```

## Move groups

A move group copies bits through views, slices, transposes and concatenations. The compiler calls
[`mark`](../../src/merlin/compiler/discovery/moves.py) to identify the
operations in a group.

Merlin rechecks each mark after a rewrite. Compare values too. A mark omits input identities, so exchanging two sources can preserve the mark.

Next → [Declare storage, transfers and timing](declare-storage-transfers-and-timing.md)
