"""Elementwise equations for active lanes with explicit rounding policies."""

from merlin.contracts.indexed import Axis, Equation, Tensor, fma, lane_arithmetic
from merlin.contracts.numerics import numerical_contract
from merlin.contracts.numerics.declarations import Float
from merlin.contracts.numerics.integer import Int, ThreadMath
from merlin.contracts.views import Numerics

from .config import MuonConfig

WORDS = ThreadMath(word=Int(32))


def floating(cfg: MuonConfig) -> tuple[Equation, Equation, Equation]:
    return lane_arithmetic(Axis("thread", cfg.threads), "float32", policy="fp32_rne")


def multiply_add(cfg: MuonConfig, *, dynamic: bool) -> Equation:
    t = Axis("thread", cfg.threads)
    x, y, c, z = (Tensor(name, (cfg.threads,), "float32") for name in ("x", "y", "c", "z"))
    return Equation(z[t], fma(x[t], y[t], c[t]), "fp32_frm" if dynamic else "fp32_rne")


def numerics() -> Numerics:
    return numerical_contract(
        "muon", formats={**WORDS.formats(), "float32": Float(e=8, m=23, name="float32")},
        unresolved=("Dynamic FMA needs the live rounding mode. No reduction order is assumed.",),
    )
