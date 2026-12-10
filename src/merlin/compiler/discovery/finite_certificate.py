"""Kernel-check the ordered, finite tile semantics against each captured BF16 result word."""

from .certificate import projected_certificate


def finite_tile_certificate(profile, lhs, rhs, expected):
    m, n, k = profile["tile_mnk"]
    cols = rhs if profile["transpose_weights"] else rhs.T
    if (lhs.shape != (m, k) or cols.shape != (n, k) or expected.shape != (m, n)
            or lhs.dtype.name != "uint8" or cols.dtype.name != "uint8" or expected.dtype.name != "uint16"):
        raise ValueError("captured operands differ from the finite tile signature")
    low, high = profile["exponent_range"]
    for operand in (lhs, cols):
        exp = (operand >> 3) & 15
        normal = (exp >= low) & (exp <= high) & ((operand & 127) != 127)
        if not (normal | ((exp == 0) & ((operand & 7) == 0))).all():
            raise ValueError("operand outside the finite normal-or-zero quantizer image")
    weights = ", ".join(str(row.tolist()) for row in cols)
    terms = ["set_option maxRecDepth 16384", "set_option maxHeartbeats 8000000",
             f"private def weights : List (List Nat) := [{weights}]"]
    for i in range(m):
        name = f"finiteRow{i}"
        terms.extend([f"theorem {name} : Merlin.FiniteDot.cells {lhs[i].tolist()} weights = {expected[i].tolist()} "
                      ":= by decide +kernel", f"#print axioms {name}"])
    return projected_certificate(["FiniteDot.lean"], terms, open_namespace="Merlin.FiniteDot")


def check_finite_step(path, solver):
    """Ask the IEEE floating-point solver for any counterexample on the declared carrier."""
    from subprocess import run

    version = run([str(solver), "-version"], check=True, text=True, capture_output=True).stdout.strip()
    result = run([str(solver), "-T:180", str(path.resolve())], check=True, text=True, capture_output=True)
    if result.stdout.strip() != "unsat":
        raise ValueError(f"ordered floating step counterexample query returned {result.stdout.strip()}")
    return {"status": "unsat", "solver": version}
