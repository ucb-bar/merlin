"""Elementwise equations for active lanes with explicit rounding policies."""

from dataclasses import dataclass

from merlin.contracts.indexed import Access, Axis, Equation, Operation, Tensor, fma
from merlin.contracts.isa.rv32 import RegisterOperand
from merlin.contracts.numerics import numerical_contract
from merlin.contracts.numerics.declarations import Float
from merlin.contracts.numerics.integer import Int, ThreadMath
from merlin.contracts.views import Numerics

from .config import CONFIG

WORDS = ThreadMath(word=Int(32))


def fp32(reg: RegisterOperand) -> Access:
    """View each active thread's integer register as binary32."""
    t = Axis("thread", CONFIG.threads)
    return Tensor(reg.name, (t.extent,), "float32")[t]


@dataclass(frozen=True)
class Binary32:
    """One rounding at writeback. Only fused operations can select a live mode here."""

    destination: RegisterOperand

    def write(self, value: Operation) -> Equation:
        return Equation(fp32(self.destination), value, "fp32_rne")

    def fma(self, a: Access, b: Access, c: Access, *, dynamic: bool = False) -> Equation:
        return Equation(fp32(self.destination), fma(a, b, c), "fp32_frm" if dynamic else "fp32_rne")


def numerics() -> Numerics:
    return numerical_contract(
        "muon", formats={**WORDS.formats(), "float32": Float(e=8, m=23, name="float32")},
        unresolved=("Dynamic FMA needs the live rounding mode. No reduction order is assumed.",),
    )
