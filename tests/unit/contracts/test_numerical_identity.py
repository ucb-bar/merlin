"""The same mapping receipt must reach test obligations and decoded instruction candidates."""

import json

import pytest

from merlin.contracts import load_design
from merlin.contracts.numerics.identity import contracts
from merlin.testgen.qualification.operations import catalog


@pytest.mark.parametrize("name", ["gemmini", "atlas", "mx_gemmini"])
def test_numerical_receipts_join_mapping_and_instruction(name):
    design = load_design(f"examples/designs/{name}/spec")
    receipts = contracts(design)
    assert receipts == json.loads(json.dumps(receipts))
    report = catalog(design)
    for key, receipt in receipts.items():
        assert receipt["semantics_sha256"] == report["mappings"][key]["semantics_sha256"]
        for instruction in report["mappings"][key]["instructions"]:
            candidates = [row for form, facts in report["forms"].items() if form.partition(".")[0] == instruction
                          for row in facts["numerical_candidates"] if row["mapping"] == key]
            assert candidates and all(row["semantics_sha256"] == receipt["semantics_sha256"] for row in candidates)


def test_lookup_function_and_packed_layout_changes_are_observable():
    design = load_design("examples/designs/atlas/spec")
    initial = contracts(design)
    rule = design.numerics["elementwise"]["relu"]
    design.numerics["functions"][rule["function"]]["expression"] = ["const", 0]
    design.numerics["elementwise"]["sqrt"]["sha256"] = "a" * 64
    changed = contracts(design)
    assert {k for k in changed if changed[k] != initial[k]} == {"relu", "sqrt"}

    design = load_design("examples/designs/mx_gemmini/spec")
    initial = contracts(design)
    packed = initial["matmul_fp6_lut"]["tensor_abi"]
    assert packed["shapes"] != initial["matmul_fp4"]["tensor_abi"]["shapes"]
    assert packed["codebook"] and packed["lane_precision"]
    key = design.software["mappings"]["matmul_fp6_lut"]["reduction"]
    design.numerics["reductions"][key]["policy"]["codebook_bytes_per_pair"] += 1
    assert contracts(design)["matmul_fp6_lut"] != initial["matmul_fp6_lut"]
