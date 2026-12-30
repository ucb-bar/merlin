"""Seeded matrix-product cases drawn from the ranges a design declares.

Graders use these for final tiers: the same seed gives the same cases, and a
case equal to a public one (same digest) is never drawn.
"""

from __future__ import annotations

import hashlib
import json
import random


def case_digest(m: int, k: int, n: int, bound: int | None, seed: int) -> str:
    """Identify a case by its shape, operand bound and data seed."""
    return hashlib.sha256(json.dumps([m, k, n, bound, seed]).encode()).hexdigest()[:16]


def declared_digests(design) -> list[str]:
    """Digests of the matrix cases the design itself declares (the public set)."""
    rows = design.application["matmuls"]
    return [case_digest(r["m"], r["k"], r["n"], r["input_bound"], r["seed"]) for r in rows]


def _limits(design):
    """Operand magnitude, reduction panel and largest declared m, k, n."""
    rows = design.application["matmuls"]
    mapping = design.software["mappings"][rows[0]["mapping"]]
    operand = design.numerics["formats"][design.numerics["reductions"][mapping["reduction"]]["operand"]]
    if operand["kind"] != "signed_integer":
        raise NotImplementedError("case drawing supports signed-integer operands")
    return 1 << (operand["bits"] - 1), mapping["tile"][2], [max(r[d] for r in rows) for d in "mkn"]


def draw_cases(design, seed: int, count: int, *, exclude=()) -> list[dict]:
    """Draw `count` distinct cases, none with a digest in `exclude`.

    Each dimension is 1, one off a panel boundary, or uniform up to the largest
    declared size; the bound is the operand's full range, only its two extremes
    (None), or uniform. A case is {name, m, k, n, bound, seed, digest}.
    """
    design.validate()
    top, panel, sizes = _limits(design)
    rng, seen, cases = random.Random(seed), set(exclude), []
    for _ in range(100 * count):
        if len(cases) == count:
            break
        m, k, n = (min(rng.choice((1, panel - 1, panel + 1, rng.randint(1, s), rng.randint(1, s))), s) for s in sizes)
        bound = rng.choice((top, None, rng.randint(1, top)))
        data = rng.randrange(1 << 31)
        digest = case_digest(m, k, n, bound, data)
        if digest not in seen:
            seen.add(digest)
            cases.append(
                {"name": f"drawn_{len(cases)}", "m": m, "k": k, "n": n, "bound": bound, "seed": data, "digest": digest}
            )
    if len(cases) < count:
        raise ValueError(f"could only draw {len(cases)} of {count} distinct cases")
    return cases


def case_operands(design, case: dict) -> tuple[list[list[int]], list[list[int]]]:
    """The case's lhs (m x k) and rhs (k x n), in [-bound, bound] clipped to the operand type.

    A bound of None draws only the operand type's two extremes.
    """
    top = _limits(design)[0]
    rng, bound = random.Random(case["seed"]), case["bound"]
    if bound is None:
        pick = lambda: rng.choice((-top, top - 1))  # noqa: E731
    else:
        pick = lambda: rng.randint(-min(bound, top), min(bound, top - 1))  # noqa: E731
    m, k, n = case["m"], case["k"], case["n"]
    return [[pick() for _ in range(k)] for _ in range(m)], [[pick() for _ in range(n)] for _ in range(k)]
