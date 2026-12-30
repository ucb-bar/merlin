"""Ordered tile updates. The weight tile stores output channels as rows."""

from merlin.contracts.indexed import Axis, Equation, Tensor, accumulate, maximum, minimum, signed_shift, sum_over
from merlin.contracts.kernels import Writeback
from merlin.contracts.numerics import numerical_contract
from merlin.contracts.numerics.arithmetic import signed
from merlin.contracts.views import Numerics

from .config import VtaConfig
from .isa_encoding import VtaEncoding as Encoding


def product(cfg: VtaConfig) -> Equation:
    b = Axis("batch", cfg.batch)
    j, k = Axis("out", cfg.block), Axis("in_channel", cfg.block)
    x = Tensor("x", (cfg.batch, cfg.block), "int8")
    w = Tensor("w", (cfg.block, cfg.block), "int8")
    a = Tensor("prior", (cfg.batch, cfg.block), "int32")
    s = Tensor("sum", (cfg.batch, cfg.block), "int32")
    return Equation(s[b, j], accumulate(a[b, j], sum_over(k, x[b, k] * w[j, k])), "wrap")


def arithmetic(cfg: VtaConfig) -> dict[int, Equation]:
    """Each lane updates one accumulator. The signed low five bits select the shift direction."""
    b, j = Axis("batch", cfg.batch), Axis("out", cfg.block)
    dst, src, result = (Tensor(name, (cfg.batch, cfg.block), "int32") for name in ("prior", "operand", "result"))
    x, y = dst[b, j], src[b, j]
    return {
        Encoding.minimum: Equation(result[b, j], minimum(x, y), "exact"),
        Encoding.maximum: Equation(result[b, j], maximum(x, y), "exact"),
        Encoding.add: Equation(result[b, j], x + y, "wrap"),
        Encoding.shift: Equation(result[b, j], signed_shift(x, y), "wrap"),
    }


# vta.cc writes the low output byte even when it clears the accumulator.
WRITEBACK = Writeback(clear="reset", readout="output", bits=8, before_clear=True)
ARITHMETIC = Writeback(clear=None, readout="output", bits=8, before_clear=True)


def numerics() -> Numerics:
    return numerical_contract("vta", formats={"byte": signed(8), "word": signed(32)}, unresolved=())
