"""Check a calibrated, finite BF16-to-byte conversion before validating any products."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from merlin.common.digest import canonical_sha256, sha256_bytes
from merlin.contracts import Design
from merlin.contracts.numerics.arithmetic import ScalarEvaluator
from merlin.contracts.numerics.declarations import BinaryFloat
from merlin.contracts.views import Record


def bf16(source: NDArray[np.float32]) -> NDArray[np.uint16]:
    """Round the input bytes independently of the frontend's BF16 cast."""
    if source.dtype != np.dtype("<f4") or not np.isfinite(source).all():
        raise ValueError("expected finite FP32 inputs")
    bits = np.ascontiguousarray(source).view("<u4")
    words = ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype("<u2")
    if np.any((words & 0x7f80) == 0x7f80):
        raise ValueError("source overflows BF16")
    return np.asarray(words, dtype=np.uint16)


def exponent(source: NDArray[np.float32], maximum: float) -> int:
    """Calibrate on the complete operand, even for a single tile witness."""
    peak = float(np.max(np.abs(source)))
    rounded = int(bf16(np.array([peak], dtype="<f4"))[0])
    x = np.array([rounded << 16], dtype="<u4").view("<f4")
    return math.frexp(float(x[0]))[1] - math.frexp(maximum)[1] if rounded else 0


def check_codes(design: Design, mapping: str, source: NDArray[np.float32], scale: int,
                actual: NDArray[np.uint8]) -> Record:
    """Compare one packed panel including padding. Report all matching signed-scale equations."""
    nums = design.numerics
    reduction = nums["reductions"][design.software["mappings"][mapping]["reduction"]]
    fmt = BinaryFloat.from_record(nums["formats"][reduction["operand"]])
    policy = design.reduction_policy(mapping)
    encoding = policy["encoding"]
    if (fmt.bits != 8 or fmt.fraction_bits < 1 or encoding["rounding"] != "rne"
            or encoding["underflow"] != "flush_after_rounding" or encoding["zero"] != "positive"
            or policy["scale"]["kind"] != "power_of_two"):
        raise ValueError("unsupported byte conversion")
    lo, hi = policy["scale"]["exponent"]
    if type(scale) is not int or not lo <= scale <= hi:
        raise ValueError("exponent is outside the scale contract")
    if (source.ndim != 2 or actual.ndim != 2 or actual.dtype != np.uint8
            or actual.shape[0] != source.shape[0] or actual.shape[1] < source.shape[1]):
        raise ValueError("incorrect packed geometry")
    words = bf16(source)
    magnitude = ((words.astype("<u4") & 32767) << 16).view("<f4")
    fraction, power = np.frexp(magnitude)
    unit = 1 << fmt.fraction_bits
    rounded = np.rint(fraction * (2 * unit)).astype(np.int32)
    biased = power - 1 + (rounded == 2 * unit) + fmt.bias - scale
    code = np.minimum(encoding["admitted_codes"][1][1], biased * unit + (rounded % unit))
    sign = (words >> 8) & 128
    expected = np.where((biased > 0) & ((words & 0x7f80) != 0), code | sign, 0).astype("u1")
    if np.any(actual[:, source.shape[1]:] != 0):
        raise ValueError("padding must be positive zero")
    different = np.argwhere(expected != actual[:, :source.shape[1]])
    if len(different):
        i, j = different[0]
        raise ValueError(f"packed word {(int(i), int(j))} differs at exponent {scale}")
    equations = []
    for name, rule in sorted(nums.get("elementwise", {}).items()):
        if (rule.get("rounding") != "function" or rule["format"] != reduction["result"]
                or rule["output"] != reduction["operand"] or "reduction" in rule):
            continue
        function = nums["functions"][rule["function"]]
        args = function["arguments"]
        if (len(args) != 2 or list(args[0][1:]) != [16, False] or not args[1][2]
                or not -(1 << (args[1][1] - 1)) <= scale < (1 << (args[1][1] - 1))
                or list(function["result"]) != [8, False]):
            continue
        result = ScalarEvaluator(function).batch(words, scale)
        equations.append({"mapping": name, "equation_sha256": canonical_sha256(function),
                          "differences": int(np.count_nonzero(result != expected))})
    return {"scope": "observed_operand_only", "exponent": scale, "source_words": source.size,
            "padding": actual.size - source.size, "packed_sha256": sha256_bytes(actual.tobytes()),
            "equations": equations}
