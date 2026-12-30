# Check floating-point equations

After this page you can read the reports on BF16 **lane operations** and mixed-format products, and tell a proof from a sample.

Integer equations can be checked exactly. Floating ones mostly cannot. The first line of [`lane_probes.py`](../../src/merlin/testgen/support/lane_probes.py) states the rule the reports follow:

```python
"""Bounded BF16 comparisons. A counterexample disproves equality, a sample cannot prove it."""
```

## Lane operations

For each BF16 lane operation, `merlin design support` searches your PyTorch for a pointwise expression that computes the same function, and writes `lanes.json`. It screens many compositions on a few representative words, then compares the best ones on all 65,536 input words:

```python
def qualify_lanes(design, *, max_candidates: int = 128, max_compositions: int = 8192) -> dict:
```

Only the full comparison establishes equality, for the PyTorch version and CPU capability recorded with it.

## Mixed products

A mixed product multiplies in one format and accumulates in another. `mixed.json` compares a logical CPU calculation with a virtual tile evaluated on the encoded operand bytes. Each comparison ends in one of two verdicts, from [`mixed.py`](../../src/merlin/testgen/support/mixed.py):

```python
                          verdict="counterexample" if comparison["mismatches"] else "sample_agreement")
```

A counterexample rules the tile out. An agreement covers those values and nothing else, so the mapping stays `source_only` until a placement check succeeds.

## Why a random sample is not enough

A machine that aligns all products to one exponent can lose a small term that an exact sum keeps. Take two products of magnitude 2¹⁶ that cancel and a third term of 2⁻¹². If one unit of the aligned sum is 2⁻⁸, the machine returns zero and the exact dot returns 2⁻¹². Operands near one never reach this case, so Merlin adds a `cancellation` probe to seeded tiles.
## A lane operation after a product

Where the design declares a path from a product to a lane operation, each case in `support.json` gains `register_handoffs`. Merlin applies the fully compared table of the lane operation to the rounded product and counts the `changed_words`. An activation that clears negative words changes a mixed-sign tile. An all-positive tile cannot tell it from an omitted instruction, so that entry is marked `indistinguishable` and gets no probe. Every entry carries `device_executed: false`.

## The quantizer

For a design with block scaling, compare its packing with a pinned reference archive, named by `MERLIN_PREP_MXQ` as in the [test guide](../../tests/README.md):

```sh
python -m merlin.testgen.qualification.probes "$SPEC" --bound \
  --reference "$MERLIN_PREP_MXQ" --out "$OUT"
```

`quantization.json` lists the cases whose packed bytes and output bits match the independent packer.

Next: [Check a design against hardware](../03-check-a-design-against-hardware/README.md)
