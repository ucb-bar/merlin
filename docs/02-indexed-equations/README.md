# Indexed equations

After this page you can describe an instruction that computes a **whole tensor**.

An indexed equation states which tensor values one instruction produces: the output element at each index, as a formula over input elements. It says nothing about how the hardware gets there. [A design with one computation](../01-describe-a-design/example-design-with-one-computation.md) is the smallest complete example.

## Write the equation

A filter instruction and a rectifier, from [`test_math_machine.py`](../../tests/integration/contracts/test_math_machine.py):

```python
    n, f, y, x = Axis("n", 1), Axis("f", 4), Axis("y", 7), Axis("x", 7)
    c, r, s = Axis("c", 3), Axis("r", 3), Axis("s", 3)
    image = Tensor("image", (1, 3, 9, 9), "int8")
    weight = Tensor("weight", (4, 3, 3, 3), "int8")
    accum = Tensor("accum", (1, 4, 7, 7), "int32")
    output = Tensor("output", accum.shape, "int32")
    filt = Equation(accum[n, f, y, x], sum_over(
        (c, r, s), image[n, c, y + r, x + s] * weight[f, c, r, s]), "exact")
    lanes = Equation(output[n, f, y, x], max_zero(accum[n, f, y, x]), "exact")
```

The output subscripts are the axes that remain, and the axes given to `sum_over` disappear, in that order. `"exact"` promises integer arithmetic with no rounding or overflow, which holds here because 27 products of two bytes fit in 32 bits. Use `"wrap"` when the result wraps at its width.

The other forms are `min_over`, `max_over`, pointwise arithmetic and two for [state and rounding](state-and-rounding-in-indexed-equations.md). Reducing every axis writes a scalar, declared as `Tensor("total", (), "int32")`.

Building an equation checks index ranks and bounds, that the axes cover the domain, and that a tensor is used consistently. It does not check capacity, layout or completion. Those need a schedule.

## Bind it to an instruction

A `Kernel` is the mapping for an indexed equation. It names the instruction form, the input stores and the output store.

```python
        "filter": Kernel("window", filt, "FILTER", ("bytes", "bytes"), "words"),
        "vector": Kernel("rectify", lanes, "RECTIFY", ("words",), "words"),
    ...
    compute = Compute(indexed=tuple(hw[key] for key in units))
        flow = hw["filter"].engine("stream").feeds(hw["vector"].engine("lanes"))
```

In a design the equations go in `nums.py`, and `sw.py` returns `compute` and `flow`. The edge says the rectifier can read what the filter wrote without a trip to the host. Leave it out and both instructions still match, each on its own.

Declare a kernel only if one issue of the instruction produces the whole tensor.

## Pages in reading order

1. [State and rounding in indexed equations](state-and-rounding-in-indexed-equations.md)
2. [Match a program against indexed equations](match-a-program-against-indexed-equations.md)
3. [Choose among instruction matches](choose-among-instruction-matches.md)
4. [Limits of indexed equation matching](limits-of-indexed-equation-matching.md)
5. [Check floating-point equations](check-floating-point-equations.md)

Next: [State and rounding in indexed equations](state-and-rounding-in-indexed-equations.md)
