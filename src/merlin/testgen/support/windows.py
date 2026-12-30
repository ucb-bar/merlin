"""Derive batched, grouped window contractions from a signed product contract."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from math import prod
from typing import Any

import numpy as np

from merlin.contracts import Design
from merlin.contracts.numerics.arithmetic import signed_dot_derivation
from merlin.verification.design_reference import matmul


@dataclass(frozen=True)
class WindowProduct:
    """N,C,spatial inputs and F,C/group,kernel filters. Padding is symmetric per axis."""

    image: tuple[int, ...]
    weights: tuple[int, ...]
    stride: tuple[int, ...]
    padding: tuple[int, ...]
    dilation: tuple[int, ...]
    groups: int = 1

    def __post_init__(self) -> None:
        rank = len(self.image) - 2
        if rank < 1 or len(self.weights) != rank + 2 or any(
            len(axis) != rank for axis in (self.stride, self.padding, self.dilation)
        ):
            raise ValueError("window rank mismatch")
        if any(type(v) is not int or v <= 0 for v in (
            *self.image, *self.weights, *self.stride, *self.dilation, self.groups
        )) or any(type(p) is not int or p < 0 for p in self.padding):
            raise ValueError("invalid window extents")
        if self.image[1] != self.weights[1] * self.groups or self.weights[0] % self.groups:
            raise ValueError("incompatible channel groups")
        if min(self.spatial) < 1:
            raise ValueError("window has no output")

    @property
    def spatial(self) -> tuple[int, ...]:
        return tuple((size + 2 * pad - span) // step + 1
                     for size, pad, span, step in zip(self.image[2:], self.padding, self.span, self.stride, strict=True))

    @property
    def span(self) -> tuple[int, ...]:
        return tuple(1 + (k - 1) * d for k, d in zip(self.weights[2:], self.dilation, strict=True))

    @property
    def mkn(self) -> tuple[int, int, int]:
        return self.image[0] * prod(self.spatial), prod(self.weights[1:]), self.weights[0] // self.groups

    def derive(self, design: Design, mapping: str) -> dict[str, Any]:
        proof = signed_dot_derivation(design, mapping, self.mkn[1])
        return dict(asdict(self), output_spatial=self.spatial, per_group_mkn=self.mkn,
                    reduction=design.software["mappings"][mapping]["reduction"], signed_dot=proof)

    def evaluate(self, design: Design, mapping: str, image: np.ndarray, weights: np.ndarray,
                 bias: np.ndarray | None = None, *,
                 dot: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None) -> list[np.ndarray]:
        """Apply the actual MAC, tile accumulation and readout equations to gathered patches."""
        if image.shape != self.image or weights.shape != self.weights:
            raise ValueError("window operands do not match the declared geometry")
        if bias is not None and bias.shape != (self.weights[0],):
            raise ValueError("expected one bias per output channel")
        padded = np.pad(image, [(0, 0), (0, 0), *((p, p) for p in self.padding)])
        axes = tuple(range(2, image.ndim))
        patches = np.lib.stride_tricks.sliding_window_view(padded, self.span, axis=axes)
        samples = tuple(slice(None, None, step) for step in (*self.stride, *self.dilation))
        patches = patches[(slice(None), slice(None), *samples)]
        m, k, n = self.mkn
        outputs = []
        for inputs, filters in zip(np.split(patches, self.groups, axis=1), np.split(weights, self.groups), strict=True):
            lhs = np.moveaxis(inputs, 1, 1 + len(axes)).reshape(m, k)
            rhs = filters.reshape(n, k).T
            product = dot(lhs, rhs) if dot else matmul(design, mapping, lhs.tolist(), rhs.tolist())
            outputs.append(np.asarray(product, dtype=np.int32).reshape(self.image[0], *self.spatial, n))
        result = np.concatenate(outputs, axis=-1)
        # Bias is a separate source operation. Its placement must be checked on the emitted interface.
        if bias is not None:
            result = result + bias.astype(np.int32)
        return [np.moveaxis(result, -1, 1).copy()]
