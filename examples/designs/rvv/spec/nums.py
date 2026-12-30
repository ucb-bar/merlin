"""Active element equations. A framework probe chooses a finite slice from the vector machine."""

from merlin.contracts.indexed import Axis, Equation, lane_arithmetic, signed_extrema
from merlin.contracts.numerics import numerical_contract
from merlin.contracts.numerics.arithmetic import signed
from merlin.contracts.views import Numerics

from .config import RvvConfig


def arithmetic(cfg: RvvConfig) -> tuple[Equation, ...]:
    lane, dtype = Axis("lane", cfg.vl), f"int{cfg.sew}"
    return lane_arithmetic(lane, dtype, policy="wrap") + signed_extrema(lane, dtype)


def numerics() -> Numerics:
    return numerical_contract("rvv", formats={f"int{n}": signed(n) for n in (8, 16, 32, 64)}, unresolved=())
