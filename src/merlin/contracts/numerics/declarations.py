"""Describe lane equations and reductions evaluated outside the scalar integer model."""

from dataclasses import dataclass

from .arithmetic import floating


@dataclass(frozen=True)
class BinaryFloat:
    """A signed binary layout. Exceptional values and rounding belong to the operation."""
    name: str
    exponent_bits: int
    fraction_bits: int
    bias: int

    def __post_init__(self):
        if self.exponent_bits < 1 or self.fraction_bits < 0:
            raise ValueError("invalid floating-point field widths")

    @property
    def bits(self):
        return 1 + self.exponent_bits + self.fraction_bits

    def record(self):
        return floating(self.name, self.bits)


def external_reduction(*, unsupported, policy=None, operand="operand", partial_sum="partial_sum",
                       accumulator="accumulator", result="result"):
    """Keep the arithmetic boundary explicit even when no independent oracle is available."""
    if not isinstance(unsupported, str) or not unsupported.strip():
        raise ValueError("external reduction requires a reason for declining scalar evaluation")
    record = dict(operand=operand, partial_sum=partial_sum, accumulator=accumulator, result=result,
                  mac=None, add=None, readout=None, unsupported=unsupported)
    if policy is not None:
        record["policy"] = policy
    return record


def lane(operation, *, format="result", rounding="exact", nan=None):
    """A primitive operation on lanes of the named format."""
    item = dict(format=format, rounding=rounding, operations=[operation])
    if nan is not None:
        item["nan"] = nan
    return item


def lane_function(operation, function, output, *, input_format="result", **extra):
    return dict(lane(operation, format=input_format, rounding="function"),
                function=function, output=output, **extra)


def unary_reference(operation, sha256, *, format="result"):
    """Pin the exact output words independently of where an evaluator stores them."""
    return dict(lane(operation, format=format, rounding="table"), sha256=sha256)
