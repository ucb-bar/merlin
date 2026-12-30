"""Bind emitted rolling-window SCF and storage to its original placement."""

from dataclasses import fields
from pathlib import Path

from merlin.common.digest import sha256_text
from merlin.compiler.frontend import ir
from merlin.compiler.placement import outlined
from merlin.compiler.target.common.pipeline.program_limits import AddressWindow
from merlin.compiler.target.systolic.spatial.rolling_window import (
    RollingWindowPlan,
    materialize_grouped_rolling_window,
    materialize_rolling_window,
    propose_rolling_window,
    read_and_verify_rolling_window,
    rolling_window_text,
)


def stage_file(root, name):
    """A backend artifact must be relative to its compile directory."""
    if not isinstance(name, str) or not name or Path(name).is_absolute():
        raise ValueError("expected a relative rolling compile artifact")
    path = (root / name).resolve(strict=True)
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError("rolling compile artifact is outside its build directory")
    return path


def placed_dispatch(source, record, index, *, design=None):
    """Recover one source-bound convolution and its emitted dispatch record."""
    if not isinstance(record, dict) or record.get("input_sha256") != sha256_text(source):
        raise ValueError("rolling compile record does not bind the placed MLIR")
    if design is not None and record.get("design_sha256") != design.sha256:
        raise ValueError("rolling compile record names another design")
    module = ir.parse_stage(source)
    outlined.verify(module, [design] if design is not None else None)
    calls = outlined.dispatches(module)
    if type(index) is not int or not 0 <= index < len(calls):
        raise ValueError("rolling dispatch index is outside the placed program")
    rows = record.get("dispatches")
    if not isinstance(rows, list) or len(rows) != len(calls):
        raise ValueError("rolling compile record does not cover the placed dispatches")
    dispatch, emitted = calls[index], rows[index]
    if (dispatch.schedule != "direct_convolution" or not isinstance(emitted, dict)
            or emitted.get("sites") != list(dispatch.sites)):
        raise ValueError("rolling compile record does not bind the selected convolution")
    if emitted.get("path") in ("rolling", "rolling_grouped"):
        require_rolling_readout(dispatch)
    return dispatch, emitted


def require_rolling_readout(dispatch):
    """The checked rolling routes implement raw output or unit-scale biased narrowing."""
    readout = dispatch.window_readout()
    biased = len(dispatch.call.operands) == 3
    if biased != (readout.scale is not None) or readout.relu or (biased and readout.scale != 1.0):
        raise ValueError("rolling readout requires raw output without bias or bias at unit scale without ReLU")


def check_schedule(dispatch, emitted, text):
    """Recover the original plan and recheck the actual row and effect IR."""
    receipt = emitted.get("rolling_window")
    if not isinstance(receipt, dict) or any(not isinstance(receipt.get(key), dict) for key in ("plan", "proof")):
        raise ValueError("selected dispatch does not have a recorded rolling plan and proof")
    plan = dict(receipt["plan"])
    cache = AddressWindow(**plan.pop("cache"))
    window = dispatch.window().window
    geometry = {field.name: tuple(getattr(window, field.name)) for field in fields(window)}
    saved_window = plan.pop("window", None)
    identity = sha256_text(ir.print_custom(dispatch.function))
    if (not isinstance(saved_window, dict)
            or {key: tuple(value) for key, value in saved_window.items()} != geometry
            or plan.pop("source_identity", None) != identity):
        raise ValueError("rolling plan differs from the placed convolution geometry or source identity")
    original = RollingWindowPlan(window, identity, cache=cache, **plan)
    proof = read_and_verify_rolling_window(text, original, output_rows=receipt["proof"].get("output_rows_per_group"))
    if any(receipt["proof"].get(key) != value for key, value in proof.items()):
        raise ValueError("rolling schedule proof differs from the recorded plan and IR")
    return original, proof


def compare_transport(dispatch, design, out, *, rows_per_group=2):
    """Probe a particular output row grouping. The operand store is an upper bound.

    A target must still allocate the cache alongside other live values and
    implement the checked awaits. A group count does not establish a fence count.
    """
    window = dispatch.window().window
    if type(rows_per_group) is not int or rows_per_group < 2:
        raise ValueError("expected at least two rows per group")
    if window.output_spatial[0] < 2:
        return {"status": "refused", "reason": "grouping requires two output rows"}
    storage = design.software["mappings"][dispatch.mapping].get("operand_storage")
    memory = design.software["memories"].get(storage, {})
    capacity = memory.get("bytes")
    alignment = memory.get("address_unit", {}).get("bytes")
    if not storage or not capacity or not alignment:
        return {"status": "refused", "reason": "missing operand capacity or address unit"}
    identity = sha256_text(ir.print_custom(dispatch.function))
    span = (window.kernel[0] - 1) * window.dilation[0] + 1
    result = {"status": "checked", "target_qualification": False}
    try:
        require_rolling_readout(dispatch)
        result["rolling_readout"] = {"status": "compatible"}
    except ValueError as exc:
        result["rolling_readout"] = {"status": "refused", "reason": str(exc)}
    for key, group in (("rolling", None), ("grouped", rows_per_group)):
        try:
            slots = span + ((group or 1) - 1) * window.stride[0]
            plan = propose_rolling_window(window, AddressWindow(storage, 0, capacity),
                                          source_identity=identity, slots=slots, alignment=alignment)
            module = (materialize_grouped_rolling_window(plan, output_rows=group)
                      if group else materialize_rolling_window(plan))
            text = rolling_window_text(module)
            proof = read_and_verify_rolling_window(text, plan, output_rows=group)
        except ValueError as exc:
            return result | {"status": "refused", "stage": key, "reason": str(exc)[:180]}
        (out / f"{key}.mlir").write_text(text)
        result[key] = {"cache_bytes": plan.required_bytes, "rows_per_group": group or 1,
                       "schedule_sha256": proof["actual_ir_sha256"],
                       "groups": proof.get("consumer_groups", proof["consumers"]),
                       "dynamic_stage_rows": proof["dynamic_stage_rows"], "conditional_on": proof["conditional_on"]}
    a, b = result["rolling"], result["grouped"]
    result["additional_cache_bytes"] = b["cache_bytes"] - a["cache_bytes"]
    result["transport_groups_removed"] = a["groups"] - b["groups"]
    return result
