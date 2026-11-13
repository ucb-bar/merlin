"""Exact staged input specialization accepts only the selected source schedule."""

import hashlib
import json
import struct
from types import SimpleNamespace

import pytest

from merlin.targetgen.native_input_specialization import load_input_specialization


def test_schedule_binding_and_rejected_source_or_abi_mutations(tmp_path):
    staged = SimpleNamespace(
        program_sha256="a" * 64,
        original_source_sha256="b" * 64,
        argument_bindings=({"kind": "input", "name": "timestep", "input_index": 0,
                            "dtype": "f32", "shape": [1]},),
    )
    values = [struct.pack("<f", value).hex() for value in (1.0, 0.9)]
    policy = {
        "schema": "merlin.application_input_specialization.v1",
        "program_sha256": staged.program_sha256,
        "source_sha256": staged.original_source_sha256,
        "argument_index": 0,
        "input_name": "timestep",
        "input_dtype": "f32",
        "input_shape": [1],
        "step_index": 1,
        "values_hex": values,
        "schedule_sha256": hashlib.sha256(bytes.fromhex("".join(values))).hexdigest(),
    }
    path = tmp_path / "policy.json"

    def read(candidate):
        path.write_text(json.dumps(candidate))
        return load_input_specialization(path, staged)

    index, data, digest = read(policy)
    assert index == 0 and data == struct.pack("<f", 0.9) and len(digest) == 64
    for changes in (
        {"program_sha256": "c" * 64},
        {"source_sha256": "c" * 64},
        {"input_name": "other"},
        {"values_hex": [values[0], "00"]},
        {"step_index": 2},
        {"schedule_sha256": "0" * 64},
    ):
        with pytest.raises(ValueError):
            read({**policy, **changes})
