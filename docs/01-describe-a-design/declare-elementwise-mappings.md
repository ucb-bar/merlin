# Declare elementwise mappings

After this page you can declare operations that act on each element or each row, and mark copies that a device can do in whole tiles.

A matrix mapping multiplies and accumulates. An **elementwise mapping** covers the rest of a datapath: a saturating sum, a pooling window, a rounded lane operation, a lookup table. You name the arithmetic in `nums.py` and bind it to instructions in `sw.py`.

## Sums and pools

The bundled Gemmini design uses the two portable integer forms. From [`elementwise.py`](../../src/merlin/contracts/numerics/elementwise.py) and the design's [`nums.py`](../../examples/designs/gemmini/spec/nums.py):

```python
#: clamp(a + b + c) of two signed tensors of one format, for a constant c. It has no tile: any shape and layout will do.
SUM = "saturating_sum"
#: The maximum over square windows of a signed tensor, whose padding never wins. The ISA says which windows a store takes.
MAX_POOL = "max_pool"
```

```python
LANES = dict(byte_sum=SUM, byte_pool=MAX_POOL)
```

Both are exact on signed integers. The memory they run in must hold the sum without overflow, at least two bits wider than the operands.

## Lane operations

A lane operation works on BF16 words, and you say how each one rounds. From the bundled Atlas design, [`nums.py`](../../examples/designs/atlas/spec/nums.py):

```python
ELEMENTWISE = dict(
    relu=lane_function("relu", "relu", "result"),
    pack_fp8=lane_function("scaled_e4m3_rne", "pack", "operand"),
    peak=lane("row_max_total_broadcast"),
    sum=lane("row_sum_f32_tree_broadcast", rounding="nearest_even", nan=NAN),
    maximum=lane("maximum"),
    minimum=lane("minimum"),
    subtract=lane("subtract", rounding="truncate", nan=NAN),
```

`lane` names a built-in operation. One that rounds, such as add, subtract, multiply or the row sum, computes in binary32 and rounds once, so it states its rounding and the NaN word it produces. Maximum, minimum and the row maximum are exact. `lane_function` points at a `@word_equation` function in the same file, here `relu` and `pack`:

```python
@word_equation
def relu(x: Word) -> Word:
    return select(x >= 0x8000, 0, x)
```

The function works on the raw 16-bit word. A set sign bit selects zero.

Loading a design checks a few limits. A lane function reads one 16-bit lane and at most one parameter for the whole tile, a literal byte or a signed cell. It holds at most 128 different expressions. A row operation that broadcasts its result needs a power-of-two width. An instruction with a scalar immediate declares no NaN word.

In `sw.py`, `LaneOps.select(isa, isa.vector_operations)` binds these names to instructions, as the same design's [`sw.py`](../../examples/designs/atlas/spec/sw.py) shows. A unit with one opcode for all operations picks one of them with a field. `LaneOps.ports(isa, "VPU_EXEC")` takes every case of that instruction in `isa.py` that names a rule of `nums.py`, and records the field values that select it and the field that counts rows. The MX-Gemmini design's [`sw.py`](../../examples/designs/mx_gemmini/spec/sw.py) uses it, and adds the operations with a scalar immediate as one more mapping, `vpu_scalar`.

## Row programs

A row program chains several instructions over one row. Each stage names an instruction and reads the inputs, earlier results or a literal 16-bit lane word.

## Move groups

A move group copies bits into complete tiles through views, slices, transposes and concatenations. The OOT compiler marks the operations of one group in its capture:

```python
def mark(members, outputs, group, name):
    """Mark the moves of one region for a move mapping of the design."""
```

After every rewrite Merlin proves the marks again. A region is a candidate only when the operations that still carry its mark copy the same elements to the same outputs. Any other region stays on the host. A region that lost all its marks leaves no refusal, so count the marks you made. The mark does not record which tensors a region reads, so only a check of values shows a swapped source. The module docstring of [`moves.py`](../../src/merlin/compiler/discovery/moves.py) has the full rule.

Next: [Declare storage, transfers and timing](declare-storage-transfers-and-timing.md)
