"""The backend contract states the rules an author otherwise meets only as failures."""

import pytest
import yaml

from merlin.targetgen import trace_check
from merlin.targetgen.contract.harness_render import logical_abi
from merlin.targetgen.contract.schemas import render_contract_text


@pytest.fixture(scope="module")
def contract():
    return yaml.safe_load(render_contract_text("mlir_oot_backend_contract.yaml", "any"))


@pytest.mark.parametrize(
    "classes, stated, found",
    [
        (["PRELOAD", "COMPUTE_PRELOADED", "FENCE"], "first accelerator instruction is a fence", "does not open with"),
        (["FENCE", "PRELOAD", "COMPUTE_PRELOADED"], "ends with a fence", "does not close with"),
        (["FENCE", "MVIN", "FLUSH", "FENCE"], "flush comes before", "FLUSH appears after"),
        (["FENCE", "MVOUT", "CONFIG_ST", "FENCE"], "configurations comes before", "CONFIG_ST appears after"),
        (["FENCE", "PRELOAD", "MVIN", "COMPUTE_PRELOADED", "FENCE"], "own preload directly before", "not preceded by"),
    ],
)
def test_each_checked_order_is_written_down(contract, classes, stated, found):
    trace = {"instructions": [{"class": name, "decoded": {}} for name in classes]}
    assert any(found in violation for violation in trace_check.check(trace, {})["violations"])
    assert any(stated in rule for rule in contract["instruction_order"])


def test_the_naming_rules_are_written_down(contract):
    assert "operand_naming: positional" in contract["logical_kernel_abi"]["result_names"]
    assert logical_abi().version == 2
