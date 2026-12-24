"""The trace rules read which instruction classes play which role from the target contract."""

from __future__ import annotations

import pytest

from merlin.common.paths import repo_root
from merlin.common.yaml import load_yaml
from merlin.targetgen import trace_check
from merlin.targetgen.target_registry import observed_contract
from merlin.targetgen.trace_check import _DEFAULT_ROLES, ProtocolRoles, check

ROLES = {
    "SYNC": ["fence"],
    "SETUP": ["config_compute"],
    "LOAD": ["movement_in"],
    "STORE": ["movement_out"],
    "STAGE": ["preload"],
    "RUN": ["compute", "compute_preloaded"],
}
CONTRACT = {"name": "unit0", "rtl_checks": {"class_roles": ROLES}}


@pytest.fixture(autouse=True)
def _no_operand_decoder(monkeypatch):
    """The invented target has no hardware facts, so nothing rebinds the trace's operands."""
    monkeypatch.setattr(trace_check, "_bound_trace_view", lambda trace, target: None)


def violations(*classes: str) -> list[str]:
    trace = {"instructions": [{"index": i, "class": name, "decoded": {}} for i, name in enumerate(classes)]}
    with observed_contract("unit0", CONTRACT):
        return check(trace, {}, target="unit0")["violations"]


def test_a_program_in_the_targets_own_class_names_passes():
    assert violations("SYNC", "SETUP", "LOAD", "STAGE", "RUN", "STORE", "SYNC") == []


@pytest.mark.parametrize(
    "classes, message",
    [
        (("LOAD", "STORE", "SYNC"), "trace does not open with a SYNC"),
        (("SYNC", "STAGE", "RUN", "SETUP", "SYNC"), "SETUP appears after first STAGE/RUN"),
        (("SYNC", "RUN", "SYNC"), "STAGE count (0) != RUN count (1)"),
        (("SYNC", "STAGE", "LOAD", "RUN", "SYNC"), "RUN at #3 is not preceded by STAGE (ignoring only SYNC)"),
    ],
)
def test_the_order_rules_apply_to_the_declared_classes(classes, message):
    assert message in violations(*classes)


def test_the_reference_contract_declares_the_classes_released_contracts_get_by_default():
    contract = load_yaml(repo_root() / "examples/gemmini/target/contracts/target_contract.yaml")
    declared, default = ProtocolRoles(contract), ProtocolRoles({"rtl_checks": ["decode_clean"]})
    for role in _DEFAULT_ROLES:
        assert (declared(role), declared.label(role)) == (default(role), default.label(role))
