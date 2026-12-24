"""Checks on the stored public cases.  Run: python -m pytest experiments/mlsys27/operation-suite"""

import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import capture_cases  # noqa: E402

SPEC = [json.loads(line) for line in (HERE / "spec-cases.jsonl").read_text().splitlines()]
FORMS = [json.loads(line) for line in (HERE / "form-cases.jsonl").read_text().splitlines()]


def leaves(value):
    return [leaf for item in value for leaf in leaves(item)] if isinstance(value, list) else [value]


def test_no_operation_repeats_a_program():
    seen = collections.Counter((case["overload"], capture_cases.canonical(case["program"])) for case in SPEC)
    assert max(seen.values()) == 1


def test_case_names_are_unique():
    names = collections.Counter(case["name"] for case in SPEC + FORMS)
    assert [name for name, uses in names.items() if uses > 1] == []


def test_every_input_tensor_varies():
    for case in SPEC:
        for tensor in case["inputs"]:
            values = leaves(tensor)
            assert len(values) > 200 or len(set(values)) == len(values), case["name"]
            assert set(values) != {0}, case["name"]


def test_the_two_sets_cover_every_device_operation():
    operations = set(json.loads((HERE / "device_operations.json").read_text()))
    assert {case["overload"] for case in SPEC + FORMS} == operations
