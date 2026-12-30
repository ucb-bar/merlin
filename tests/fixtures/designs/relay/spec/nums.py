"""Active threads compute independently on signed words."""

from merlin.contracts.indexed import Axis, Equation, lane_arithmetic, signed_extrema
from merlin.contracts.numerics import numerical_contract
from merlin.contracts.numerics.arithmetic import signed
from merlin.contracts.views import Numerics

from .config import CONFIG, RelayConfig


def arithmetic(cfg: RelayConfig) -> tuple[Equation, ...]:
    axis, dtype = Axis("thread", cfg.threads), f"int{cfg.bits}"
    return lane_arithmetic(axis, dtype, policy="wrap") + signed_extrema(axis, dtype)


def numerics() -> Numerics:
    return numerical_contract("relay", formats={f"int{CONFIG.bits}": signed(CONFIG.bits)}, unresolved=())
