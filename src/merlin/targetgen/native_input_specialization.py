"""Bind a selected application input to exact schedule bytes at compile time."""

import json
from hashlib import sha256
from pathlib import Path


def load_input_schedule(path, staged):
    """Return one byte-bound argument, every scheduled value, and the policy digest.

    The same authenticated policy as a specialization; its ``step_index`` is
    not used because every step is compiled into one lifted application.
    """
    index, _, digest = load_input_specialization(path, staged)
    policy = json.loads(Path(path).read_bytes())
    return index, tuple(bytes.fromhex(value) for value in policy["values_hex"]), digest


def load_input_specialization(path, staged):
    """Return one byte-bound argument and a digest of its complete schedule.

    The staged program and original source hashes prevent a policy for another
    capture from silently changing a runtime input. The selected value becomes
    a declared source constant in the ordinary semantic translator.
    """
    raw = Path(path).read_bytes()
    policy = json.loads(raw)
    fields = {
        "schema",
        "program_sha256",
        "source_sha256",
        "argument_index",
        "input_name",
        "input_dtype",
        "input_shape",
        "step_index",
        "values_hex",
        "schedule_sha256",
    }
    if (
        not isinstance(policy, dict)
        or set(policy) != fields
        or policy["schema"] != "merlin.application_input_specialization.v1"
    ):
        raise ValueError("application input specialization has invalid schema or fields")
    index, step, values = policy["argument_index"], policy["step_index"], policy["values_hex"]
    if (
        policy["program_sha256"] != staged.program_sha256
        or policy["source_sha256"] != staged.original_source_sha256
        or type(index) is not int
        or not 0 <= index < len(staged.argument_bindings)
        or type(step) is not int
        or not isinstance(values, list)
        or not values
        or not 0 <= step < len(values)
        or any(
            not isinstance(value, str)
            or not value
            or len(value) % 2
            or any(char not in "0123456789abcdef" for char in value)
            for value in values
        )
    ):
        raise ValueError("application input specialization is not bound to the selected source schedule")
    binding = staged.argument_bindings[index]
    if (
        binding
        != {
            "kind": "input",
            "name": policy["input_name"],
            "input_index": binding.get("input_index"),
            "dtype": policy["input_dtype"],
            "shape": policy["input_shape"],
        }
        or not isinstance(policy["input_name"], str)
        or not policy["input_name"]
        or policy["input_dtype"] not in {"i1", "f32", "f64", "bf16", "i32", "i64"}
        or not isinstance(policy["input_shape"], list)
        or not policy["input_shape"]
        or any(type(dim) is not int or dim <= 0 for dim in policy["input_shape"])
    ):
        raise ValueError("application input specialization differs from the staged input ABI")
    width = {"i1": 1, "f32": 4, "f64": 8, "bf16": 2, "i32": 4, "i64": 8}[policy["input_dtype"]]
    size = width
    for dim in policy["input_shape"]:
        size *= dim
    if any(len(value) != size * 2 for value in values):
        raise ValueError("application input specialization has a different tensor byte length")
    schedule = b"".join(bytes.fromhex(value) for value in values)
    if policy["input_dtype"] == "i1" and any(byte not in (0, 1) for byte in schedule):
        raise ValueError("application Boolean input specialization has noncanonical bytes")
    if sha256(schedule).hexdigest() != policy["schedule_sha256"]:
        raise ValueError("application input specialization schedule digest differs")
    return index, bytes.fromhex(values[step]), sha256(raw).hexdigest()
