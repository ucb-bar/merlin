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

from merlin.targetgen.core_aten_bounded import _CONTRACTION_AXES, _REDUCTION_PACKETS, _packet
from merlin.targetgen.core_aten_cases import resolve_overload
from merlin.targetgen.frontend_trace import loads_frontend_trace
from merlin.targetgen.op_form_regimes import FormBounds, classify_capsule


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


def distinct_calls(
    calls: Sequence[tuple[str, str, Mapping[str, Any]]], bounds: FormBounds
) -> tuple[tuple[str, str, str], ...]:
    """The smallest call of each regime of each overload, as ``(overload, partition name, arguments JSON)``."""
    smallest: dict[tuple[str, str], tuple] = {}
    for label, overload, arguments in calls:
        shapes = [tensor["shape"] for tensor in tensors_of(arguments)]
        if not shapes or any(0 in shape for shape in shapes):
            continue
        regimes = call_regimes(overload, arguments, bounds)
        encoded = json.dumps(arguments, sort_keys=True, separators=(",", ":"), allow_nan=False)
        candidate = (sum(map(math.prod, shapes)), encoded, label)
        key = overload, json.dumps(regimes, sort_keys=True)
        smallest[key] = min(smallest.get(key, candidate), candidate)
    named, used = [], {}
    for (overload, _regimes), (_size, encoded, label) in sorted(
        smallest.items(), key=lambda item: (item[0][0], item[1])
    ):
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
