"""Replay captured ATen signatures with PyTorch's metadata-only shape rules."""

import ast
from itertools import groupby

from merlin.testgen.workload.study_geometry import tensor_signature


class ShapeInputError(Exception):
    """The capture lacks inputs required for a metadata replay."""


def _attribute(torch, value, expected):
    if not isinstance(value, str) or not value.startswith("torch."):
        raise ShapeInputError(f"expected a captured torch.{expected} value, got {value!r}")
    attribute = getattr(torch, value.removeprefix("torch."), None)
    if not isinstance(attribute, getattr(torch, expected)):
        raise ShapeInputError(f"unknown torch.{expected} value {value!r}")
    return attribute


def _dimensions(values):
    if not all(str(value).isdecimal() for value in values):
        raise ShapeInputError("symbolic input extents or strides require the original graph constraints")
    return tuple(map(int, values))


def _literal(value):
    special = {"inf": float("inf"), "-inf": -float("inf"), "nan": float("nan")}
    try:
        return special[value] if value in special else ast.literal_eval(value)
    except (SyntaxError, ValueError) as error:
        raise ShapeInputError(f"cannot replay scalar expression {value!r} without its graph") from error


def _argument(torch, value, expected):
    if expected.kind() == "OptionalType":
        return None if value in (None, "None") else _argument(torch, value, expected.getElementType())
    if expected.kind() == "ListType":
        return [_argument(torch, child, expected.getElementType()) for child in value]
    if expected.kind() == "TensorType" and isinstance(value, dict):
        if value["layout"] != "torch.strided":
            raise ShapeInputError(f"{value['layout']} requires additional captured layout metadata")
        return torch.empty_strided(_dimensions(value["shape"]), _dimensions(value["stride"]),
                                   dtype=_attribute(torch, value["dtype"], "dtype"))
    torch_types = {"ScalarType": "dtype", "Layout": "layout", "MemoryFormat": "memory_format"}
    if str(expected) in torch_types:
        return _attribute(torch, value, torch_types[str(expected)])
    if str(expected) == "Device":
        return torch.device(value)
    if str(expected) == "str" or not isinstance(value, str):
        return value
    # The frontend can preserve a scalar literal on a Tensor overload, as with
    # aten.mul.Tensor(x, 0.125). Let ATen handle the same wrapped scalar.
    return _literal(value)


def _output_ports(value):
    return [{key: port[key] for key in ("port", "shape", "stride", "dtype", "layout")}
            for port in tensor_signature({"result": value})]


def _normalize_outputs(ports):
    symbols = {}

    def expr(value):
        text = str(value)
        pieces = []
        for ident, group in groupby(text, lambda ch: ch.isalnum() or ch == "_"):
            token = "".join(group)
            if ident and token.startswith("u") and token[1:].isdecimal():
                token = symbols.setdefault(token, f"u{len(symbols)}")
            pieces.append(token)
        return "".join(pieces)

    return [port | {key: None if port[key] is None else [expr(dim) for dim in port[key]]
                    for key in ("shape", "stride")} for port in ports]


def shape_contract(signature):
    """Infer output metadata without allocating operands or running arithmetic."""
    import torch
    from m2m.coverage import signature as describe
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    namespace, packet, variant = signature["overload"].split(".", 2)
    op = getattr(getattr(torch.ops.aten, packet, None), variant, None) if namespace == "aten" else None
    if op is None:
        return {"status": "unresolved", "reason": "overload is absent from the installed ATen registry"}
    env = ShapeEnv()
    try:
        with FakeTensorMode(allow_fallback_kernels=False, shape_env=env), torch.no_grad():
            schema = op._schema.arguments
            types = {argument.name: argument.real_type for argument in schema}
            args = [_argument(torch, value, schema[index].real_type) for index, value in enumerate(signature["args"])]
            kwargs = {key: _argument(torch, value, types[key]) for key, value in signature["kwargs"].items()}
            result = describe(op(*args, **kwargs))
    except ShapeInputError as error:
        return {"status": "unresolved", "reason": str(error)}
    except (AttributeError, IndexError, KeyError, NotImplementedError, RuntimeError, TypeError, ValueError) as error:
        detail = str(error).splitlines()
        return {"status": "unresolved", "reason": f"{type(error).__name__}: {detail[0] if detail else ''}"}
    inferred = _normalize_outputs(_output_ports(result))
    expected = _normalize_outputs(_output_ports(signature["result"]))
    if not expected and not inferred:
        return {"status": "no_tensor_result", "inferred_result": result, "result_matches": result == signature["result"]}
    fields = ("port", "shape", "dtype", "layout")
    metadata_match = ([tuple(p[key] for key in fields) for p in expected] ==
                      [tuple(p[key] for key in fields) for p in inferred])
    return {"status": "matched" if metadata_match else "different_result_metadata",
            "stride_matches": [p["stride"] for p in expected] == [p["stride"] for p in inferred],
            "shape_depends_on_data": bool(env.var_to_range),
            "result_ports": inferred,
            "symbol_ranges": {str(symbol): [str(bounds.lower), str(bounds.upper)]
                              for symbol, bounds in env.var_to_range.items()}}


def audit_shapes(report):
    """Check each distinct captured call once and preserve all of its application sites."""
    import torch

    entries = {}
    for capture in report["captures"]:
        for phase in capture["phases"]:
            for key, signature in phase["aten_signatures"].items():
                if key not in entries:
                    entries[key] = {"overload": signature["overload"], **shape_contract(signature), "origins": []}
                entries[key]["origins"].append({"application": capture["application"], "phase": phase["phase"],
                                                 "sites": signature["sites"]})
    return {"schema": "merlin.aten_shape_audit.v1", "torch": torch.__version__, "signatures": entries}
