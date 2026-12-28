"""Synthesize unary BF16 expressions. Short evaluations rank candidates, never prove equality."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from heapq import nsmallest
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from torch import Tensor

Operator = Callable[..., "Tensor"]


@dataclass(frozen=True)
class Term:
    """A typed expression and its short evaluation. Only installed ATen overloads are called."""

    source: str
    sample: Tensor
    op: Operator | None = None
    args: tuple[Term | float, ...] = ()

    def __call__(self, x: Tensor) -> Tensor:
        if self.op is None:
            return x
        return self.op(*(a(x) if isinstance(a, Term) else a for a in self.args))


def _operators(inventory: dict) -> Iterator[tuple[Operator, int]]:
    """Default arguments only. Limit binary operators to the core ATen pointwise set."""
    import torch

    for key in sorted(inventory):
        _, name, overload = key.split(".")
        op = getattr(getattr(torch.ops.aten, name), overload)
        schema = op._schema
        if (schema.is_mutable or torch.Tag.nondeterministic_seeded in op.tags
                or torch.Tag.pointwise not in op.tags or len(schema.returns) != 1
                or str(schema.returns[0].type) != "Tensor"
                or any(a.alias_info for a in [*schema.arguments, *schema.returns])):
            continue
        required = [a for a in schema.arguments if not a.has_default_value()]
        if len(required) not in (1, 2) or any(a.kwarg_only or str(a.type) != "Tensor" for a in required):
            continue
        if len(required) == 1 or torch.Tag.core in op.tags:
            yield op, len(required)


def _apply(op: Operator, *args: Term | float) -> Term:
    value = op(*(a.sample if isinstance(a, Term) else a for a in args))
    source = ", ".join(a.source if isinstance(a, Term) else repr(a) for a in args)
    return Term(f"{op}({source})", value, op, args)


def _compose(x: Term, values: list[Term], predicates: list[Term], unary: list[Operator],
             binary: list[Operator], inventory: dict) -> Iterator[tuple]:
    """An expression has at most two call levels and one independent tensor input."""
    import torch

    if "aten.where.ScalarSelf" in inventory:
        for condition in predicates:
            for scalar in (0.0, 1.0, -1.0):
                yield torch.ops.aten.where.ScalarSelf, condition, scalar, x
    for value in values:
        for op in binary:
            yield op, x, value
            yield op, value, x
        for op in unary:
            yield op, value


def synthesize(inventory: dict, x: Tensor, references: list[tuple[dict, np.ndarray]],
               limit: int, compositions: int) -> tuple[list[Term], dict]:
    """Try all direct operators first, then prioritize compositions matching reference samples."""
    import torch

    # Include both signs of zero, subnormals, unit values, ties, infinities and NaNs.
    edges = np.array([0, 1, 127, 128, 0x3b80, 0x3f00, 0x3f80, 0x3f81, 0x4000, 0x7f7f, 0x7f80, 0x7f81, 0x7fc0])
    indices = np.unique(np.concatenate((edges, edges | 0x8000, np.arange(0, 65536, 509))))
    targets = np.stack([r[indices] for _, r in references])
    leaf = Term("x", x[indices])
    direct, constants, predicates, unary, binary = [], [], [], [], []
    excluded = {}
    for op, arity in _operators(inventory):
        try:
            term = _apply(op, *((leaf,) * arity))
        except (RuntimeError, TypeError, ValueError) as error:
            excluded[str(op)] = type(error).__name__
            continue
        if term.sample.shape != leaf.sample.shape:
            continue
        if term.sample.dtype == torch.bool:
            predicates.append(term)
        elif term.sample.dtype == torch.bfloat16:
            (unary if arity == 1 else binary).append(op)
            direct.append(term)
    for name in ("zeros_like", "ones_like"):
        if f"aten.{name}.default" in inventory:
            constants.append(_apply(getattr(torch.ops.aten, name).default, leaf))

    search = {"max_depth": 2, "max_candidates": limit, "max_compositions": compositions,
              "screen_words": len(indices), "direct": len(direct), "attempted": 0, "screened": 0,
              "composition_limit_reached": False, "excluded": excluded}

    def proposals() -> Iterator[Term]:
        for op, *args in _compose(leaf, constants + direct, predicates, unary, binary, inventory):
            if search["attempted"] == compositions:
                search["composition_limit_reached"] = True
                break
            search["attempted"] += 1
            try:
                candidate = _apply(op, *args)
            except (RuntimeError, TypeError, ValueError):
                continue
            if candidate.sample.dtype == x.dtype and candidate.sample.shape == leaf.sample.shape:
                search["screened"] += 1
                yield candidate

    def score(term: Term) -> tuple[int, int, str]:
        actual = term.sample.view(torch.uint16).numpy()
        distances = np.count_nonzero(targets != actual, axis=1)
        return int(distances.min()), len(term.source), term.source

    remaining = max(0, limit - len(direct))
    selected = nsmallest(remaining, proposals(), key=score)
    search["candidate_limit_reached"] = len(direct) + search["screened"] > limit or remaining == 0
    search["truncated"] = search["composition_limit_reached"] or search["candidate_limit_reached"]
    return direct[:limit] + selected, search
