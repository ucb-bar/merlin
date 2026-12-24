"""Seeded random calls of the target's operations, for a grading run whose seed no compiler could know.

The inputs are those of the fixed target suite: the dtypes of the software spec, extents up to the largest one the
hardware facts give, and the calls of the workloads. The seed decides the rest: shapes, integer arguments, scalars and
tensor values. Eager PyTorch decides which calls are legal, and gives every expected result.
"""

from __future__ import annotations

import functools
import itertools
import json
import math
import random
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from merlin.targetgen.core_aten_bounded import (
    _CONTRACTION_AXES,
    _CREATION_PACKETS,
    _LEFT_OUT,
    _RESULT_TYPE,
    BoundedCoverageProfile,
    _argument_values,
    _captured_arguments,
    _case_id,
    _control_options,
    _first_payload_tensor,
    _in_profile_dtype,
    _json_name,
    _map_arguments,
    _packet,
    _payload,
    _payload_tensors,
    _replace_argument,
    _takes_result_type,
    _transform_dtype,
    _transform_shape,
    bounded_suite_digest,
    leave_result_type_out,
    require_shown,
    what_a_result_hides,
)
from merlin.targetgen.core_aten_cases import case_document_from_arguments, decode_arguments, resolve_overload

# A drawn case stays small, because the fixed suite already overflows the on-chip stores.
MAX_DRAWN_ELEMENTS = 1 << 14
CASES_WITHOUT_SCALARS = 3
_MAX_TRIES = 40

# Takes the reason that stopped one drawn call.
Refuse = Callable[[Exception], None]

# One case of an operation and dtype starts from each kind, so its scalars span all the kinds that eager accepts.
SCALAR_KINDS: dict[str, Callable[[random.Random], int | float]] = {
    "negative": lambda draw: draw.choice([-draw.randint(1, 100), -draw.uniform(0.01, 100)]),
    "integer": lambda draw: draw.randint(2, 127),
    "fractional": lambda draw: draw.choice([draw.uniform(0.01, 1), draw.uniform(1, 100)]),
    "tiny": lambda draw: draw.choice([-1, 1]) * 10 ** draw.uniform(-30, -6),
    "huge": lambda draw: draw.choice([draw.randint(1 << 20, (1 << 31) - 1), 10 ** draw.uniform(5, 30)]),
}


class Refusals:
    """Why drawn calls were left out: one entry for each distinct reason, however many calls it stopped."""

    def __init__(self) -> None:
        self._stopped: dict[str, Counter[str]] = {}

    def add(self, call: str, refusal: Exception) -> None:
        self._stopped.setdefault(_reason(refusal), Counter())[call] += 1

    def to_list(self) -> list[dict[str, Any]]:
        return [
            {"reason": reason, "count": calls.total(), "calls": sorted(calls)}
            for reason, calls in sorted(self._stopped.items())
        ]


def _reason(refusal: Exception) -> str:
    """The first line of a message, without the numbers that differ from one drawn call to the next."""
    line = str(refusal).partition("\n")[0]
    text = "".join("N" if digits else "".join(run) for digits, run in itertools.groupby(line, str.isdigit))
    text = text.replace("-N", "N")
    while "N, N" in text:
        text = text.replace("N, N", "N")
    return f"{type(refusal).__name__}: {text}"


def fresh_cases(
    overload: str,
    canonical_case: Mapping[str, Any],
    profile: BoundedCoverageProfile,
    seed: int,
    refusals: Refusals | None = None,
) -> list[dict[str, Any]]:
    """Three cases for each dtype eager accepts, or one for each kind of scalar if the operation takes a number.

    One more case leaves the result type out, where the target can hold every value of PyTorch's default type.
    ``refusals`` collects why eager or the target refused the other drawn calls.
    """
    refusals = refusals if refusals is not None else Refusals()
    canonical_case = _in_profile_dtype(overload, canonical_case, profile)
    count = len(SCALAR_KINDS) if _number_arguments(overload) else CASES_WITHOUT_SCALARS
    cases = []
    for dtype in profile.dtypes:
        refuse = functools.partial(refusals.add, f"{overload}/{dtype}")
        if not _takes_dtype(overload, canonical_case, dtype, refuse):
            continue
        for index in range(count + _takes_result_type(overload)):
            for attempt in range(_MAX_TRIES):
                draw = random.Random(f"{seed}/{overload}/{dtype}/{index}/{attempt}")
                # The first case starts from a workload call. The canonical call replaces one that has no such dtype.
                calls = profile.workload_calls if index == 0 and attempt < _MAX_TRIES // 4 else ()
                bases = [json.loads(call) for owner, _name, call in calls if owner == overload]
                try:
                    case = _drawn_case(
                        overload, canonical_case, profile, dtype, index, draw, bases, index == count, refuse
                    )
                except Exception as refusal:  # noqa: BLE001 -- eager decides which drawn calls are legal
                    refuse(refusal)
                else:
                    cases.append(case)
                    break
    return cases


def _takes_dtype(overload: str, canonical_case: Mapping[str, Any], dtype: str, refuse: Refuse) -> bool:
    try:
        args, kwargs = _transform_dtype(overload, *decode_arguments(canonical_case["arguments"]), dtype)
    except ValueError as refusal:
        refuse(refusal)
        return False
    return _legal(overload, args, kwargs, refuse)


def fresh_suite(
    cases: Sequence[Mapping[str, Any]],
    *,
    pytorch_version: str,
    profile: BoundedCoverageProfile,
    generator_sha256: str,
    seed: int,
    refusals: Refusals,
) -> dict[str, Any]:
    drawn = {(case["overload"], case["partition_assignment"]["dtype"]) for case in cases}
    document = {
        "schema_version": 1,
        "name": "core-aten-fresh-draw-v1",
        "draw_seed": seed,
        "pytorch_version": pytorch_version,
        "profile": profile.to_dict(),
        "profile_sha256": profile.sha256,
        "generator_sha256": generator_sha256,
        "without_cases": sorted({f"{name}/{dtype}" for name in profile.overloads for dtype in profile.dtypes}
                                - {f"{name}/{dtype}" for name, dtype in drawn}),
        "refused_draws": refusals.to_list(),
        "selected_count": len(cases),
        "selected_cases": list(cases),
    }  # fmt: skip
    return document | {"suite_sha256": bounded_suite_digest(document)}


def _number_arguments(overload: str) -> list[str]:
    schema = resolve_overload(overload)._schema.arguments
    return [argument.name for argument in schema if str(argument.type) in {"number", "Optional[number]"}]


def _drawn_case(
    overload,
    canonical_case,
    profile,
    dtype: str,
    index: int,
    draw: random.Random,
    bases: Sequence,
    default_type: bool,
    refuse: Refuse,
) -> dict[str, Any]:
    """One drawn case. Raises the reason if the call, with all its drawn arguments, is no legal case."""
    args, kwargs = _drawn_arguments(overload, canonical_case, profile, dtype, index, draw, bases, refuse)
    if default_type:
        args, kwargs = leave_result_type_out(overload, args, kwargs, profile)
    _require_legal(overload, args, kwargs)
    hidden = what_a_result_hides(overload, args, kwargs)
    require_shown(hidden)
    given = _argument_values(overload, args, kwargs)
    documents = [
        case_document_from_arguments(
            overload,
            *_copies(overload, args, kwargs),
            comparison=str(canonical_case["comparison"]),
            rng_seed=int(canonical_case["rng_seed"]),
        )
        for _run in range(2)
    ]
    if json.dumps(documents[0], sort_keys=True) != json.dumps(documents[1], sort_keys=True):
        raise ValueError("two runs of the call gave different results")
    controls = {f"control:{name}": _json_name(given[name]) for name in _number_arguments(overload) if name in given}
    if default_type:
        controls[_RESULT_TYPE] = _LEFT_OUT
    assignment = {"dtype": dtype, "layout": "contiguous", "shape": f"draw_{index}", "values": "drawn", **controls}
    identity = {"case_id": _case_id(overload, assignment), "partition_assignment": assignment}
    return {**documents[0], **({"not_shown": hidden} if hidden else {}), **identity}


def _drawn_arguments(
    overload, canonical_case, profile, dtype: str, index: int, draw: random.Random, bases: Sequence, refuse: Refuse
):
    if bases:
        args, kwargs = _transform_dtype(overload, *_captured_arguments(overload, draw.choice(bases)), dtype)
    else:
        args, kwargs = _transform_dtype(overload, *decode_arguments(canonical_case["arguments"]), dtype)
        if _packet(overload) in _CREATION_PACKETS or _payload_tensors(overload, args, kwargs):
            args, kwargs = _transform_shape(overload, args, kwargs, "drawn", _drawn_shape(overload, profile, draw))
    args, kwargs = _map_arguments(
        overload, args, kwargs, lambda tensor, name: _drawn_values(tensor, draw) if _payload(name) else tensor
    )
    numbers = _number_arguments(overload)
    # Each drawn argument stays only if eager accepts the call with it.
    for name, value in _argument_values(overload, args, kwargs).items():
        if name in numbers:
            continue
        for option in _drawn_options(overload, args, kwargs, name, value, draw):
            changed = _replace_argument(overload, args, kwargs, name, option)
            if _legal(overload, *changed, refuse):
                args, kwargs = changed
                break
    kinds = list(SCALAR_KINDS)
    for position, name in enumerate(numbers):
        first = kinds[index % len(kinds)] if position == 0 else draw.choice(kinds)
        for kind in [first] * 8 + draw.sample(kinds, len(kinds)):
            scalar = SCALAR_KINDS[kind](draw)
            changed = _replace_argument(overload, args, kwargs, name, scalar)
            if _fits(scalar, dtype) and _legal(overload, *changed, refuse):
                args, kwargs = changed
                break
    return args, kwargs


def _fits(scalar: int | float, dtype: str) -> bool:
    """Whether an integer scalar is a value of an integer dtype, as the captured constant must be."""
    import torch

    exact = getattr(torch, dtype)
    if type(scalar) is float or exact.is_floating_point:
        return True
    return torch.iinfo(exact).min <= scalar <= torch.iinfo(exact).max


def _drawn_shape(overload: str, profile: BoundedCoverageProfile, draw: random.Random):
    contraction = _packet(overload) in _CONTRACTION_AXES
    shapes = profile.contraction_shapes if contraction else profile.target_shapes
    longest = max((extent for _name, shape in shapes for extent in shape), default=max(profile.extents, default=8))

    def extent() -> int:
        # Uniform in the logarithm: a small extent is as likely as a large one.
        return min(longest, int(math.exp(draw.uniform(0, math.log(longest + 1)))))

    if contraction:
        return {axis: extent() for axis in "mkn"}
    return tuple(extent() for _axis in range(draw.randint(1, 4)))


def _drawn_values(tensor, draw: random.Random):
    import torch

    count = tensor.numel()
    if tensor.dtype == torch.bool:
        values = [draw.random() < 0.5 for _ in range(count)]
    elif tensor.is_floating_point():
        values = [draw.choice([draw.uniform(-1, 1), draw.uniform(-1000, 1000)]) for _ in range(count)]
    else:
        info = torch.iinfo(tensor.dtype)
        small = min(info.max, 127)
        ranges = [(info.min, info.max), (max(info.min, -small), small)]
        values = [draw.choice([info.min, info.max]) if draw.random() < 0.05 else draw.randint(*draw.choice(ranges))
                  for _ in range(count)]  # fmt: skip
    return torch.tensor(values, dtype=tensor.dtype).reshape(tensor.shape)


def _drawn_options(overload: str, args, kwargs, name: str, value: Any, draw: random.Random) -> list[Any]:
    """Values to try for one argument that is no number: its partitions, drawn axes or drawn integers."""
    first = _first_payload_tensor(overload, _argument_values(overload, args, kwargs))
    rank = first.ndim if first is not None else 0
    integers = isinstance(value, (list, tuple)) and all(type(item) is int for item in value)
    if name.startswith("dim"):
        if type(value) is int and rank:
            return [draw.randint(-rank, rank - 1)]
        if value is None or integers:
            axes = draw.sample(range(rank), rank)
            # All axes are nearly always legal, so they come last: only a permutation needs them.
            return [axes[: draw.randint(1, max(rank, 1))], axes]
        return []
    known = _control_options(overload, args, kwargs).get(f"control:{name}")
    if known is not None:
        return draw.sample(list(known.values()), len(known))
    longest = max(first.shape, default=1) if first is not None else 1

    def integer(old: int) -> int:
        return draw.choice([old, draw.randint(0, 3), draw.randint(0, longest)])

    if type(value) is int:
        return [integer(value) for _try in range(4)]
    return [type(value)(map(integer, value)) for _try in range(8)] if integers and value else []


def _copies(overload: str, args, kwargs):
    return _map_arguments(overload, args, kwargs, lambda tensor, _name: tensor.clone())


def _legal(overload: str, args, kwargs, refuse: Refuse) -> bool:
    try:
        _require_legal(overload, args, kwargs)
    except Exception as refusal:  # noqa: BLE001 -- a refusal is the answer
        refuse(refusal)
        return False
    return True


def _require_legal(overload: str, args, kwargs) -> None:
    """Raise unless eager accepts the call and gives a small finite result that is not empty."""
    import torch

    def run(call_args, call_kwargs):
        with torch.no_grad():
            result = resolve_overload(overload)(*call_args, **call_kwargs)
        return list(result) if isinstance(result, (list, tuple)) else [result]

    # The meta device gives the result's size before any memory is spent on it.
    planned = run(*_map_arguments(overload, args, kwargs, lambda tensor, _name: tensor.to("meta")))
    elements = sum(tensor.numel() for tensor in planned)
    if not elements:
        raise ValueError("the result has no element to check")
    if elements > MAX_DRAWN_ELEMENTS:
        raise ValueError("the result has more elements than a drawn case may have")
    results = run(*_copies(overload, args, kwargs))
    # The capture worker reads a result as packed bytes. Torch calls a lone element packed at any stride.
    if not all(tensor.contiguous().reshape(-1).stride() == (1,) for tensor in results):
        raise ValueError("the capture cannot read the layout of the result")
    if not all(bool(torch.isfinite(tensor).all()) for tensor in results):
        raise ValueError("the result is not finite")
