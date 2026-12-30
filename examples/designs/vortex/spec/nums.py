"""Active threads execute independent low-word arithmetic."""

from merlin.contracts.indexed import Axis, Equation, lane_arithmetic
from merlin.contracts.numerics import numerical_contract
from merlin.contracts.numerics.arithmetic import signed
from merlin.contracts.views import Numerics

from .config import VortexConfig


def arithmetic(cfg: VortexConfig) -> tuple[Equation, Equation, Equation]:
    return lane_arithmetic(Axis("thread", cfg.threads), "int32", policy="wrap")


def numerics() -> Numerics:
    return numerical_contract("vortex", formats={"int32": signed(32)}, unresolved=())
