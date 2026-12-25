"""Every bundled design round-trips its instruction words and payloads."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("target", ["gemmini", "atlas", "mx_gemmini", "nvdla"])
def test_instruction_and_payload_records_round_trip(target):
    module = importlib.util.spec_from_file_location("check_shared", Path(__file__).with_name("check_shared.py"))
    checker = importlib.util.module_from_spec(module)
    module.loader.exec_module(checker)
    report = checker.check(ROOT / "examples/designs" / target / "spec")
    assert report["target"] == target and report["checked"]["instructions"] > 0
