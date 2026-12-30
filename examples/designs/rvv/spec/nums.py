"""Integer equations over VL active elements. SEW controls the wrap width."""

from merlin.contracts.numerics import numerical_contract
from merlin.contracts.numerics.integer import Int, VectorMath, Wrap
from merlin.contracts.views import Numerics


class RvvMath(VectorMath):
    elements = (Int(8), Int(16), Int(32), Int(64))
    integer = Wrap(signed_minmax=True)


def numerics() -> Numerics:
    return numerical_contract("rvv", formats=RvvMath.formats(), unresolved=())
