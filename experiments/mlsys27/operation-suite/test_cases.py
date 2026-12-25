"""Checks on the stored public cases.  Run: python -m pytest experiments/mlsys27/operation-suite"""

import collections
import json
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
SOFTWARE_SPEC = HERE.parents[2] / "examples/gemmini/target/software-spec.yaml"
sys.path.insert(0, str(HERE))

import capture_cases  # noqa: E402
import coverage_table  # noqa: E402
import reduce_forms  # noqa: E402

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
        if case["name"].endswith("/past_mac_width"):
            continue
        for tensor in case["inputs"]:
            values = leaves(tensor)
            if not values:
                continue
            # A truth value has only two values to vary between.
            possible = 2 if type(values[0]) is bool else len(values)
            assert len(values) > 200 or len(set(values)) == min(possible, len(values)), case["name"]
            assert set(values) != {0}, case["name"]


def test_a_constant_input_overflows_one_multiply_accumulate():
    """The one reason for a constant input: only the range minimum, as deep as the spec allows, gets past the width."""
    semantics = yaml.safe_load(SOFTWARE_SPEC.read_text())["numerical_semantics"]
    arithmetic = semantics["internal_arithmetic"]
    low = -(1 << (arithmetic["signed_operand_bits"] - 1))
    limit = 1 << (arithmetic["mac_result_bits"] - 1)
    cases = [case for case in SPEC if case["name"].endswith("/past_mac_width")]
    assert len(cases) == 2
    for case in cases:
        left, _right = case["inputs"]
        assert {value for tensor in case["inputs"] for value in leaves(tensor)} == {low}
        assert len(left[0]) * low * low >= limit > (len(left[0]) - 1) * low * low


def test_a_result_that_shows_less_says_so():
    """An expected result with equal elements passes a compiler that puts them in the wrong places."""
    for case in SPEC:
        values = leaves([case["golden"]])
        if len(values) > 1 and len(set(values)) == 1:
            assert "result" in case["not_shown"], case["name"]


def test_an_operand_and_a_result_of_other_types_appear_in_both_directions():
    pairs = {
        (frozenset(reduce_forms.input_types(case["program"])), *reduce_forms.result_types(case["expected"]))
        for case in SPEC
    }
    assert {(frozenset({"i32"}), "int8"), (frozenset({"i8", "i32"}), "int32")} <= pairs


def test_a_second_reduction_of_the_forms_changes_nothing():
    assert reduce_forms.reduce_forms(FORMS, SPEC) == FORMS
    assert len(SPEC + FORMS) <= 320


def test_the_readme_states_what_the_cases_prove():
    assert coverage_table.table(SPEC, FORMS) in (HERE / "README.md").read_text()


def test_the_two_sets_cover_every_device_operation():
    operations = set(json.loads((HERE / "device_operations.json").read_text()))
    assert {case["overload"] for case in SPEC + FORMS} == operations


def test_the_193_harness_splits_operations_as_the_spec_does():
    roster = json.loads((HERE.parent / "h193/canon193.json").read_text())
    device = {row["overload"] for row in roster if row["klass"] == "DEVICE57"}
    assert device == {case["overload"] for case in SPEC + FORMS}
