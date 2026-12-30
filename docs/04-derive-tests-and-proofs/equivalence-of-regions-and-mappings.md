# Equivalence of regions and mappings

After this page you can explain why Merlin admitted or refused a region of a program for a mapping.

A region may run on the device only when its indexing, arithmetic and observable results agree with a mapping. The example is the signed-byte **matrix product** of the bundled Gemmini design: 8-bit operands, a 20-bit partial sum over 16 terms and a 32-bit accumulator.

## One multiply-accumulate

A frontend rarely leaves `p + a*b` in that exact shape. Merlin compares expressions as polynomials modulo the result width, so two spellings of the same function match. From [`test_equivalence.py`](../../tests/unit/contracts/test_equivalence.py):

```python
    target = polynomial("x * y")["expression"]
    proof = prove_equation(polynomial("(x * (y + 1) - x + 256) & 511"), target)
    assert proof == {"modulus": 256, "coefficients": [{"variables": ["x", "y"], "coefficient": 1}]}
    for expression in ("x*x", "(x*y) & 127", "x*y+1", "max(x*y, 0)"):
        assert prove_equation(polynomial(expression), target) is None
```

The first expression reduces to one `xy` term modulo 256, so it is the same product. The four others are not. Sign matters too: a zero-extended byte `0xff` contributes 255 where sign extension gives −1.

## The whole reduction

For `C[i,j] = Σₖ A[i,k] B[k,j]` modular equality is not enough. The sum must never leave the range the hardware holds, at any step. The [range check](../../src/merlin/contracts/numerics/arithmetic.py) bounds every prefix:

| Scope | Bound | Consequence |
|---|---|---|
| A 16-term panel | 16 × 128² = 262,144 | Every prefix fits signed 20 bits |
| A K-term reduction | K × 128² < 2³¹ | Every panel boundary fits signed 32 bits |
| K = 131,072 | All inputs −128 reach 2³¹ | The exact signed result is refused |

A batch dimension adds the same index to A, B and C. Broadcasting changes the index map and needs its own check.

## On your design

`merlin design support` writes one directory per case, as [deriving tests](README.md) shows. Its `candidates.json` holds the **proof** under `regions[].derivation` and each refusal with its reason. A witness checks its own inputs. The equation and the bounds cover the whole domain.

Next: [Output rounding order and product grouping](output-rounding-order-and-product-grouping.md)
