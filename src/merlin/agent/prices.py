"""Token prices, for reporting cost and enforcing a spend cap.

Merlin ships no prices: they change and differ by account, so a run or a study
names them, in USD per million tokens. Without a price, cost is unknown (``None``),
never zero. Cached input is part of input and reasoning is part of output, as in
:class:`merlin.agent.codex.events.Usage`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Price:
    input: float
    cached_input: float
    output: float

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> Price | None:
        if not data:
            return None
        return cls(float(data["input"]), float(data.get("cached_input", data["input"])), float(data["output"]))


def cost(usage: Mapping[str, int] | None, price: Price | None) -> float | None:
    """USD for ``usage`` (a ``Usage.to_dict()``), or None when usage or price is unknown."""
    if usage is None or price is None:
        return None
    cached = usage.get("cached_input_tokens", 0)
    fresh = max(usage.get("input_tokens", 0) - cached, 0)
    return (fresh * price.input + cached * price.cached_input + usage.get("output_tokens", 0) * price.output) / 1e6


__all__ = ["Price", "cost"]
