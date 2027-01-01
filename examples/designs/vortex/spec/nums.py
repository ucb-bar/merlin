"""Active threads execute independent low-word integer arithmetic."""

from merlin.contracts.numerics import numerical_contract
from merlin.contracts.numerics.integer import Int, ThreadMath
from merlin.contracts.views import Numerics

WORDS = ThreadMath(word=Int(32))


def numerics() -> Numerics:
    return numerical_contract("vortex", formats=WORDS.formats(), unresolved=())
