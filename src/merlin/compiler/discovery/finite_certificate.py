"""Kernel-check the ordered, finite tile semantics against each captured BF16 result word."""

from merlin.contracts.numerics.recipes import PROVED_EXPONENT_RANGES

from .certificate import PROOFS, projected_certificate


def _high(profile):
    if profile["exponent_range"] not in PROVED_EXPONENT_RANGES:
        raise ValueError("unsupported finite exponent range")
    return profile["exponent_range"][1]


def finite_step_query(profiles):
    """The widest declared range covers every nested operand domain."""
    high = max(_high(profile) for profile in profiles)
    return (PROOFS / "FiniteStep.smt2").read_text().replace("#xf", f"#x{high:x}", 1)


def finite_tile_certificate(profile, lhs, rhs, expected):
    m, n, k = profile["tile_mnk"]
    cols = rhs if profile["transpose_weights"] else rhs.T
    if (lhs.shape != (m, k) or cols.shape != (n, k) or expected.shape != (m, n)
            or lhs.dtype.name != "uint8" or cols.dtype.name != "uint8" or expected.dtype.name != "uint16"):
        raise ValueError("captured operands differ from the finite tile signature")
    high = _high(profile)
    for operand in (lhs, cols):
        exp = (operand >> 3) & 15
        magnitude = operand & 0x7f
        if ((exp > high) | (magnitude == 0x7f) | ((exp == 0) & (magnitude != 0))).any():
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
