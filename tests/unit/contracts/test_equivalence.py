from itertools import permutations
from pathlib import Path

import numpy as np

from merlin.compiler.frontend.ir import parse
from merlin.compiler.discovery import discover
from merlin.contracts import load_design, scalar
from merlin.contracts.numerics.arithmetic import signed_dot_derivation
from merlin.contracts.numerics.equivalence import prove_equation
from merlin.contracts.numerics.readout import equivalent_round_clamp_orders
from merlin.testgen import generate_matmul
from merlin.verification.reference import evaluate


def test_modular_identity_and_unknown():
    def polynomial(expression):
        return scalar("f", [("x", 8, True), ("y", 8, True)], [8, True], expression)

    target = polynomial("x * y")["expression"]
    proof = prove_equation(polynomial("(x * (y + 1) - x + 256) & 511"), target)
    assert proof == {"modulus": 256, "coefficients": [{"variables": ["x", "y"], "coefficient": 1}]}
    for expression in ("x*x", "(x*y) & 127", "x*y+1", "max(x*y, 0)"):
        assert prove_equation(polynomial(expression), target) is None


def test_source_distributivity_and_target_bounds():
    design = load_design(Path(__file__).resolve().parents[3] / "examples/designs/gemmini/spec")
    original = generate_matmul(design, "partial_tiles")["program"]
    product = "%product = arith.muli %wide_a, %wide_b : i32"
    expanded = original.replace(product, """%one = arith.constant 1 : i32
      %increment = arith.addi %wide_b, %one : i32
      %expanded = arith.muli %wide_a, %increment : i32
      %product = arith.subi %expanded, %wide_a : i32""")
    assert expanded != original
    proof = discover(design, expanded)["regions"][0]["derivation"]
    assert proof["source"]["equation"]["modulus"] == 2**32
    assert proof["dot"]["partial_abs_bound"] == 16 * 128**2
    assert discover(design, original)["regions"][0]["derivation"] == proof
    lhs = np.resize(np.array([-128, 127, -1, 0, 1], np.int8), (17, 33))
    rhs = np.resize(np.array([127, -128, 1, 0], np.int8), (33, 19))
    actual, = evaluate(parse(expanded), [lhs, rhs])
    np.testing.assert_array_equal(actual, lhs.astype(np.int32) @ rhs.astype(np.int32))
    for source in (expanded.replace("subi %expanded, %wide_a", "subi %expanded, %one"),
                   expanded.replace("%wide_b, %one : i32", "%wide_b, %one overflow<nsw> : i32"),
                   original.replace("extsi", "extui")):
        assert discover(design, source)["regions"] == []
    for operands, signature in (("", ""), ("%next,%sum", "i32,i32")):
        malformed = original.replace("linalg.yield %next : i32",
                                     f'"linalg.yield"({operands}) : ({signature}) -> ()')
        assert not discover(design, malformed)["regions"]
    assert signed_dot_derivation(design, "matmul", 131071)
    assert signed_dot_derivation(design, "matmul", 131072) is None

    mac = design.numerics["functions"]["mac"]
    lhs, rhs, partial = (arg[0] for arg in mac["arguments"])
    for equation, accepted in ((f"{partial} + {rhs} * ({lhs} + 1) - {rhs}", True),
                               (f"{partial} + {rhs} * ({lhs} + 1)", False)):
        design.numerics["functions"]["mac"] = scalar("mac", mac["arguments"], mac["result"], equation)
        design.validate()
        regions = discover(design, expanded)["regions"]
        assert bool(regions) == accepted
        if accepted:
            assert regions[0]["derivation"] == proof


def test_round_clamp_closure_uses_fixed_points():
    assert set(equivalent_round_clamp_orders(-128, 127)) == set(permutations(("round_even", "lower", "upper")))
    orders = equivalent_round_clamp_orders(-127.5, 127)
    assert all(order.index("round_even") < order.index("lower") for order in orders)
    assert len(orders) == 3
