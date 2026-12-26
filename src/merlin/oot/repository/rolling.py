"""Bind emitted rolling-window SCF and storage to its original placement."""

from dataclasses import fields
from pathlib import Path

from merlin.common.digest import sha256_text
from merlin.compiler.frontend import ir
from merlin.compiler.placement import outlined
from merlin.compiler.target.common.pipeline.program_limits import AddressWindow
from merlin.compiler.target.systolic.spatial.rolling_window import (
    RollingWindowPlan, read_and_verify_rolling_window,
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
    return dispatch, emitted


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
