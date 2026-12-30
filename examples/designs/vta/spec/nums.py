"""Ordered tile updates. The weight tile stores output channels as rows."""

from dataclasses import replace

from merlin.contracts.indexed import (
    Axis,
    Equation,
    Tensor,
    accumulate,
    maximum,
    minimum,
    signed_shift,
    sum_over,
)
from merlin.contracts.kernels import Writeback
from merlin.contracts.numerics import numerical_contract
from merlin.contracts.numerics.arithmetic import signed
from merlin.contracts.views import Numerics

from .config import VtaConfig
from .isa_encoding import VtaEncoding as Encoding


def product(cfg: VtaConfig) -> Equation:
    b = Axis("batch", cfg.batch)
    j, k = Axis("out", cfg.block), Axis("in_channel", cfg.block)
    shape = (cfg.batch, cfg.block)
    x = Tensor("x", shape, "int8")
    w = Tensor("w", (cfg.block, cfg.block), "int8")
    prior = Tensor("prior", shape, "int32")
    result = Tensor("sum", shape, "int32")
    dot = sum_over(k, x[b, k] * w[j, k])
    return Equation(result[b, j], accumulate(prior[b, j], dot), "wrap")


def arithmetic(cfg: VtaConfig) -> dict[int, Equation]:
    """Each lane updates one accumulator. The signed low five bits select the shift direction."""
    b, j = Axis("batch", cfg.batch), Axis("out", cfg.block)
    shape = (cfg.batch, cfg.block)
    x = Tensor("prior", shape, "int32")[b, j]
    y = Tensor("operand", shape, "int32")[b, j]
    out = Tensor("result", shape, "int32")[b, j]
    return {
        Encoding.minimum: Equation(out, minimum(x, y), "exact"),
        Encoding.maximum: Equation(out, maximum(x, y), "exact"),
        Encoding.add:     Equation(out, x + y, "wrap"),
        Encoding.shift:   Equation(out, signed_shift(x, y), "wrap"),
    }


# vta.cc writes the low output byte even when it clears the accumulator.
WRITEBACK = Writeback(clear="reset", readout="output", bits=8, before_clear=True)
ARITHMETIC = replace(WRITEBACK, clear=None)


def numerics() -> Numerics:
    return numerical_contract("vta", formats={"byte": signed(8), "word": signed(32)}, unresolved=())
