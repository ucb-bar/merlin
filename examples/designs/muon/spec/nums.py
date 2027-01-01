"""Elementwise equations for active lanes with explicit rounding policies."""

from merlin.contracts.indexed import Access, Axis, Equation, Tensor, fma
from merlin.contracts.isa.rv32 import RegisterOperand
from merlin.contracts.numerics import numerical_contract
from merlin.contracts.numerics.declarations import Float
from merlin.contracts.numerics.integer import Int, ThreadMath, Wrap
from merlin.contracts.views import Numerics

from .config import CONFIG

WORDS = ThreadMath(word=Int(32), integer=Wrap())
RNE = "fp32_rne"  # Round once to nearest, ties to even.
FRM = "fp32_frm"  # Fused multiply-add reads the live rounding mode.


def fp32(reg: RegisterOperand) -> Access:
    """View each active thread's integer register as binary32."""
    t = Axis("thread", CONFIG.threads)
    return Tensor(reg.name, (t.extent,), "float32")[t]


def fused(dst: Access, a: Access, b: Access, c: Access, *, dynamic: bool = False) -> Equation:
    """Compute a * b + c exactly, then round once at the destination."""
    return dst.write(fma(a, b, c), FRM if dynamic else RNE)


def numerics() -> Numerics:
    return numerical_contract(
        "muon", formats={**WORDS.formats(), "float32": Float(e=8, m=23, name="float32")},
        unresolved=("Dynamic FMA needs the live rounding mode. No reduction order is assumed.",),
    )
