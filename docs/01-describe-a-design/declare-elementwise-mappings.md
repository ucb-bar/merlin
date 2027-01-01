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

A lane operation works on BF16 words, and you say how each one rounds. The first entries in [Atlas](../../examples/designs/atlas/spec/nums.py) show the choices.

```python
ELEMENTWISE = dict(
    relu=lane_function("clear_negative_bf16", "relu", "result"),
    pack_fp8=lane_function("scaled_e4m3_rne", "pack", "operand"),
    peak=lane("row_max_total_broadcast"),
    sum=lane("row_sum_f32_tree_broadcast", rounding="nearest_even", nan=NAN),
    maximum=lane("maximum"),
    minimum=lane("minimum"),
    subtract=lane("subtract", rounding="truncate", nan=NAN),
```

`lane` names a built-in operation. One that rounds, such as add, subtract, multiply or the row sum, computes in binary32 and rounds once, so it states its rounding and the NaN word it produces. Maximum, minimum and the row maximum are exact. `lane_function` points at a `@word_equation` function in the same file, such as `relu` and `pack`.

```python
@word_equation
def relu(x: Word) -> Word:
    return select(x >= BF16_SIGN, 0, x)
```

The function works on the raw 16-bit word. A set sign bit selects zero.

Loading a design checks a few limits. A lane function reads one 16-bit lane and at most one parameter for the whole tile, a literal byte or a signed cell. It holds at most 128 different expressions. A row operation that broadcasts its result needs a power-of-two width. An instruction with a scalar immediate declares no NaN word.

The [software view](../../examples/designs/atlas/spec/sw.py) selects the
instruction groups for the vector unit.

```python
lanes = LaneOps.select(isa, (*isa.vector_operations, *isa.permutations))
```

## Row programs

A row program chains several instructions over one row. Each stage names an instruction and reads the inputs, earlier results or a literal 16-bit lane word.

## Move groups

A move group copies bits into complete tiles through views, slices, transposes and concatenations. The compiler calls
[`mark`](../../src/merlin/compiler/discovery/moves.py) to identify the
operations in a group.

After every rewrite Merlin proves the marks again. A region is a candidate only when the operations that still carry its mark copy the same elements to the same outputs. Any other region stays on the host. A region that lost all its marks leaves no refusal, so count the marks you made. The mark does not record which tensors a region reads, so only a check of values shows a swapped source. The module docstring of [`moves.py`](../../src/merlin/compiler/discovery/moves.py) has the full rule.

Next → [Declare storage, transfers and timing](declare-storage-transfers-and-timing.md)
