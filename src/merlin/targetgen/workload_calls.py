"""Operator calls of captured workloads: the shapes and scalar arguments the bounded suite must also cover.

The demand inventory decides which captures may be read and refuses held-out models. It records shapes and dtypes but
no scalar argument, so the arguments come from the frontend trace the inventory binds to each capture.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from merlin.targetgen.core_aten_bounded import (
    _CONTRACTION_AXES,
    _REDUCTION_PACKETS,
    MAX_STORED_ELEMENTS,
    _argument_values,
    _packet,
    _shapes_past_bounds,
    contraction_regimes,
    operand_forms,
)
from merlin.targetgen.core_aten_cases import case_document, core_aten_cases, decode_arguments, resolve_overload
from merlin.targetgen.frontend_trace import loads_frontend_trace
from merlin.targetgen.op_form_regimes import UNDERIVABLE, FormBounds, classify_capsule


def is_tensor(value: Any) -> bool:
    return isinstance(value, Mapping) and "shape" in value


def tensors_of(value: Any) -> list[Mapping[str, Any]]:
    """Every tensor description inside one argument value or argument mapping."""
    if is_tensor(value):
        return [value]
    items = value.values() if isinstance(value, Mapping) else value if isinstance(value, (list, tuple)) else ()
    return [tensor for item in items for tensor in tensors_of(item)]


def captured_calls(inventory: Mapping[str, Any], overloads: Sequence[str]) -> Iterator[tuple[str, str, dict]]:
    """``(workload, overload, arguments by schema name)`` of each Core ATen call in the inventoried captures.

    A tensor argument is its shape and dtype. An argument that names a dtype or a memory format is left out: the
    suite chooses those itself.
    """
    for label, application in sorted(inventory["applications"].items()):
        source = application["frontend_trace"]
        if source is None:
            raise ValueError(f"workload {label!r} has no frontend trace, so its operator arguments are unknown")
        raw = Path(source["source_path"]).read_bytes()
        trace = loads_frontend_trace(raw)
        if (
            hashlib.sha256(raw).hexdigest() != source["sha256"]
            or trace["mlir"]["sha256"] != application["capture_sha256"]
        ):
            raise ValueError(f"the frontend trace of workload {label!r} does not belong to its capture")
        nodes = trace["graphs"]["prepared"]["nodes"]
        results = {result["id"]: result for node in nodes for result in node["results"]}
        for node in nodes:
            if node["op"] == "call_function" and node["target"] in overloads:
                yield label, node["target"], _arguments(node, results)


_UNSTATED = object()


def _arguments(node: Mapping[str, Any], results: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    names = [argument.name for argument in resolve_overload(node["target"])._schema.arguments]
    given = dict(zip(names, node["args"], strict=False)) | node["kwargs"]
    values = {name: _value(value, results) for name, value in given.items()}
    return {name: value for name, value in values.items() if value is not _UNSTATED}


def _value(value: Any, results: Mapping[str, Mapping[str, Any]]) -> Any:
    if isinstance(value, list):
        return [_value(item, results) for item in value]
    if not isinstance(value, dict):
        return value
    if "value_id" in value:
        return {name: results[value["value_id"]][name] for name in ("shape", "dtype")}
    return _UNSTATED


def call_regimes(overload: str, arguments: Mapping[str, Any], bounds: FormBounds) -> dict[str, str]:
    """The form regimes of one call."""
    axes = _CONTRACTION_AXES.get(_packet(overload))
    family = "contraction" if axes else "reduction" if _packet(overload) in _REDUCTION_PACKETS else "movement"
    shapes = [tensor["shape"] for tensor in tensors_of(arguments)]
    longest_row = max((shape[-1] for shape in shapes if shape), default=1)
    element_bits = bounds.element_bits.value if bounds.element_bits else None
    capsule: dict[str, Any] = {
        "operation": {"op": family, "attributes": {}},
        "inputs": [{"name": str(index), "role": "input", "shape": shape} for index, shape in enumerate(shapes)],
    }
    if element_bits and longest_row:
        size = math.ceil(longest_row * element_bits / 8)
        capsule["form_evidence"] = {"max_contiguous_bytes": {"value": size, "source": "longest row of the call"}}
    if axes and "stride" in arguments:
        _outputs, channels, height, width = arguments["weight"]["shape"]
        window = {name: arguments[name] for name in ("stride", "padding", "dilation")}
        capsule["operation"]["attributes"] = {"kh": height, "kw": width, "ci": channels, **window}
    elif axes:
        left, right = (name for name, carried in axes.items() if "k" in carried)
        inputs = ((left, "input"), (right, "weight"))
        capsule["inputs"] = [
            {"name": name, "role": role, "shape": arguments[name]["shape"][-2:]} for name, role in inputs
        ]
        capsule["operation"]["op"] = "matmul"
    return classify_capsule(capsule, bounds, family=family)


def _derived_regimes(overload: str, bounds: FormBounds) -> set[tuple[str, str]]:
    """The regimes the canonical case and the shapes derived from ``bounds`` already show for one overload."""
    args, kwargs = decode_arguments(case_document(core_aten_cases()[overload])["arguments"])
    canonical = {
        name: {"shape": list(value.shape)} if hasattr(value, "shape") else value
        for name, value in _argument_values(overload, args, kwargs).items()
    }
    shapes, contractions = _shapes_past_bounds(bounds)
    if _packet(overload) in _CONTRACTION_AXES:
        derived = [contraction_regimes(*extents, bounds) for _name, extents in contractions]
    else:
        derived = [call_regimes(overload, {"self": {"shape": extents}}, bounds) for _name, extents in shapes]
    return {pair for regimes in (call_regimes(overload, canonical, bounds), *derived) for pair in regimes.items()}


def _elements(arguments: Mapping[str, Any]) -> int:
    return sum(math.prod(tensor["shape"]) for tensor in tensors_of(arguments))


def _unusable(arguments: Mapping[str, Any]) -> str | None:
    """Why no case can hold this call, or None."""
    if any(0 in tensor["shape"] for tensor in tensors_of(arguments)):
        return "an operand has no element"
    if _elements(arguments) > MAX_STORED_ELEMENTS:
        return f"the operands have more than the {MAX_STORED_ELEMENTS} elements a case stores"
    return None


def dropped_calls(
    calls: Sequence[tuple[str, str, Mapping[str, Any]]],
) -> tuple[tuple[str, int, tuple[str, ...]], ...]:
    """The calls no case can hold, as ``(reason, number of calls, their overloads)`` for each distinct reason."""
    dropped: dict[str, list[str]] = {}
    for _label, overload, arguments in calls:
        if reason := _unusable(arguments):
            dropped.setdefault(reason, []).append(overload)
    return tuple((reason, len(found), tuple(sorted(set(found)))) for reason, found in sorted(dropped.items()))


def distinct_calls(
    calls: Sequence[tuple[str, str, Mapping[str, Any]]], bounds: FormBounds
) -> tuple[tuple[str, str, str], ...]:
    """The calls that show a form regime or an operand type that no derived shape and no smaller call shows.

    Each is ``(overload, partition name, arguments JSON)``. ``dropped_calls`` records the calls no case can hold.
    """
    ordered = []
    for label, overload, arguments in calls:
        if _unusable(arguments) is None:
            encoded = json.dumps(arguments, sort_keys=True, separators=(",", ":"), allow_nan=False)
            ordered.append((overload, _elements(arguments), encoded, label, arguments))
    shown: dict[str, set[tuple[str, str]]] = {}
    named, used = [], {}
    for overload, _size, encoded, label, arguments in sorted(ordered, key=lambda call: call[:4]):
        if overload not in shown:
            shown[overload] = _derived_regimes(overload, bounds)
        regimes = {item for item in call_regimes(overload, arguments, bounds).items() if item[1] != UNDERIVABLE}
        regimes |= {("operand", form) for form in operand_forms(overload, arguments)}
        if new := regimes - shown[overload]:
            shown[overload] |= new
            index = used[overload, label] = used.get((overload, label), 0) + 1
            named.append((overload, f"{label}_{index}", encoded))
    return tuple(named)


def distinct_scalars(
    calls: Sequence[tuple[str, str, Mapping[str, Any]]],
) -> tuple[tuple[str, str, tuple[int | float, ...]], ...]:
    """Every finite value the calls give each number argument, as ``(overload, argument, values)``."""
    found: dict[tuple[str, str], set[float]] = {}
    for _label, overload, arguments in calls:
        for argument in resolve_overload(overload)._schema.arguments:
            value = arguments.get(argument.name)
            numeric = str(argument.type) in {"number", "Optional[number]"} and type(value) in {int, float}
            if numeric and math.isfinite(value):
                found.setdefault((overload, argument.name), set()).add(value)
    return tuple((*key, tuple(sorted(values))) for key, values in sorted(found.items()))
