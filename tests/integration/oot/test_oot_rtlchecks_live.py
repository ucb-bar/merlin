"""``merlin oot rtl-checks`` end to end: compile with the Gemmini fixture compiler, trace on Spike, check.

Skipped unless the RISC-V toolchain, Spike and the RTL facts (``MERLIN_RTL_FACTS``, environment or
``.env``) are found. Each program takes a second or two.
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "unit" / "oot"))
from gemmini_fixture import make_gemmini_compiler  # noqa: E402

from merlin.oot import cli
from merlin.oot.grading import rtlchecks  # noqa: E402
from merlin.oot.grading import run as execution  # noqa: E402


def _ready() -> bool:
    try:
        rtlchecks.spike(execution.Tools.find())
        rtlchecks.facts_path(None, "gemmini")
    except execution.ToolsMissing:
        return False
    return True


pytestmark = pytest.mark.skipif(not _ready(), reason="no toolchain, spike or MERLIN_RTL_FACTS")


def _verdict(tmp_path, capsys, fault=None, *argv) -> dict:
    repo = make_gemmini_compiler(tmp_path / "r", fault=fault)
    raw = json.loads((repo / "merlin-oot.json").read_text())
    raw["accepts"] = ["matmul", "matmul_bias", "matmul_chain"]
    (repo / "merlin-oot.json").write_text(json.dumps(raw))
    assert cli.main(["rtl-checks", str(repo), "--verdict", "--out", str(tmp_path / "out"), *argv]) == 0
    return json.loads(capsys.readouterr().out)


def test_a_correct_gemmini_compiler_is_clean(tmp_path, capsys):
    verdict = _verdict(tmp_path, capsys, None, "--seed", "5", "--count", "3", "--max-dim", "40")
    assert verdict["advisory"] and verdict["passed"], [c for c in verdict["checks"] if not c["passed"]]
    assert len(verdict["checks"]) == 3 * 8 and verdict["metrics"]["findings"] == 0
    # 40x17x23 in 16x16 tiles: 3x2 output tiles, 2 k-steps of 4 commands each, one store per tile, 4 configurations.
    assert verdict["metrics"]["commands_by_program"]["matmul_0_40x17x23"] == 6 * (2 * 4 + 1) + 4
    trace = json.loads((tmp_path / "out" / "matmul_0_40x17x23" / "trace.json").read_text())
    assert trace["schema"] == rtlchecks.SCHEMA and trace["returned"]


def test_a_correct_chain_is_clean_across_both_products(tmp_path, capsys):
    """The experiment's tier draws matmul_chain too: two dependent products, the int8 boundary on the host."""
    verdict = _verdict(tmp_path, capsys, None, "--seed", "5", "--count", "1", "--max-dim", "40",
                       "--families", "matmul_chain")  # fmt: skip
    assert verdict["passed"], [c for c in verdict["checks"] if not c["passed"]]
    # 40x17x23, then 40x23x17: each product 3x2 output tiles of 2 k-steps, one store per tile, 4 configurations.
    assert verdict["metrics"]["commands_by_program"] == {"matmul_chain_0_40x17x23": 2 * (6 * (2 * 4 + 1) + 4)}
    trace = json.loads((tmp_path / "out" / "matmul_chain_0_40x17x23" / "trace.json").read_text())
    assert [p["name"] for p in trace["params"] if p["output"]] == ["out0", "out1"]
    coverage = next(c for c in verdict["checks"] if c["name"].endswith("/output_store_coverage"))
    assert coverage["passed"] and "all 2 output(s)" in coverage["detail"]


@pytest.mark.parametrize("family", ["matmul", "matmul_chain"])
@pytest.mark.parametrize(
    "fault, check",
    [("funct", "funct_legal"), ("bounds", "local_address_bounds"), ("fence", "fence_before_return"),
     ("config", "config_before_use")],
)  # fmt: skip
def test_each_injected_fault_is_found(tmp_path, capsys, fault, check, family):
    verdict = _verdict(tmp_path, capsys, fault, "--seed", "5", "--count", "1", "--max-dim", "40", "--families", family)
    failed = {c["name"].split("/", 1)[1] for c in verdict["checks"] if not c["passed"]}
    assert check in failed and verdict["advisory"] and not verdict["passed"]
    assert failed <= {check, "output_store_coverage"}  # a missing store configuration leaves the pitch unknown
