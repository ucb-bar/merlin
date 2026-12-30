"""``merlin oot rtl-checks`` end to end: compile with the Gemmini fixture compiler, trace on Spike, check.

Skipped unless the RISC-V toolchain and Spike are found. Each program takes a second or two.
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
    except execution.ToolsMissing:
        return False
    return True


pytestmark = pytest.mark.skipif(not _ready(), reason="needs the RISC-V toolchain and Spike of a Chipyard checkout (set MERLIN_EXT_CHIPYARD)")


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
    assert len(verdict["checks"]) == 3 * 9 and verdict["metrics"]["findings"] == 0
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


def test_trace_checks_outputs_passed_on_the_stack(tmp_path):
    tools = execution.Tools.find()
    params = [execution.Param(f"arg{i}", "i32", (1,)) for i in range(8)]
    params += [execution.Param("out0", "i32", (1,), True), execution.Param("out1", "i32", (1,), True)]
    harness = tmp_path / "trace.c"
    harness.write_text(rtlchecks.trace_harness("stack output", params, execution.inputs_for(params, 0, 0)))
    source = tmp_path / "forward.c"
    source.write_text("#include <stdint.h>\n" + execution.prototype(params) + " { *out0 = *arg0; *out1 = *arg7; }\n")
    elf = tmp_path / "stack.elf"
    assert not tools.link([harness, source], elf)
    trace = rtlchecks.capture(tools, elf, params, "stack output")
    assert trace.returned and not trace.error
    outputs = {p["address"] for p in trace.params if p["output"]}
    assert len(outputs) == 2
    assert {event["addr"] for event in trace.events if event["op"] == "store"} == outputs


@pytest.mark.parametrize("family", ["matmul", "matmul_chain"])
@pytest.mark.parametrize(
    "fault, check",
    [("funct", "decode_clean"), ("bounds", "local_address_bounds"), ("fence", "fence_before_return"),
     ("config", "set_before_use")],
)  # fmt: skip
def test_each_injected_fault_is_found(tmp_path, capsys, fault, check, family):
    verdict = _verdict(tmp_path, capsys, fault, "--seed", "5", "--count", "1", "--max-dim", "40", "--families", family)
    failed = {c["name"].split("/", 1)[1] for c in verdict["checks"] if not c["passed"]}
    assert check in failed and verdict["advisory"] and not verdict["passed"]
    # A missing store configuration leaves the pitch unknown. The spec's command rules see all but a missing fence.
    assert failed <= {check, "local_address_bounds", "output_store_coverage", "transfer_limits", "program_result"}
    assert ("transfer_limits" in failed) == (fault != "fence")
