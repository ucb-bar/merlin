"""Deterministic matrix-product tests from the public design requirements."""

from .cases import case_digest, case_operands, declared_digests, draw_cases
from .design import generate_matmul

__all__ = ["case_digest", "case_operands", "declared_digests", "draw_cases", "generate_matmul"]
