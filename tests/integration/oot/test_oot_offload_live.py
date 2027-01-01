"""``merlin oot offload`` end to end: compile, run on Spike with and without its RoCC commands, judge.

Skipped unless the RISC-V toolchain and a pinned Spike with the accelerator are found (``MERLIN_EXT_CHIPYARD``, environment or
``.env``). Each program takes about a second.
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "unit" / "oot"))
from gemmini_fixture import make_gemmini_compiler
from oot_fixtures import make_compiler

from merlin.oot import cli
from merlin.oot.grading import run as execution


def _ready() -> bool:
    try:
        return bool(execution.select("gemmini", fidelity="functional", tools=execution.Tools.find()))
    except execution.ToolsMissing:
        return False


pytestmark = pytest.mark.skipif(not _ready(), reason="needs the RISC-V toolchain and Spike of a Chipyard checkout (set MERLIN_EXT_CHIPYARD)")


def _verdict(repo: Path, tmp_path, capsys, *argv) -> dict:
    raw = json.loads((repo / "merlin-oot.json").read_text())
    raw["accepts"] = ["matmul", "matmul_bias"]
    (repo / "merlin-oot.json").write_text(json.dumps(raw))
    assert cli.main(["offload", str(repo), "--verdict", "--out", str(tmp_path / "out"), "--seed", "5", *argv]) == 0
    return json.loads(capsys.readouterr().out)


def test_a_compiler_for_the_accelerator_passes(tmp_path, capsys):
    verdict = _verdict(make_gemmini_compiler(tmp_path / "r"), tmp_path, capsys, "--count", "3", "--max-dim", "40")
    assert verdict["passed"], [c for c in verdict["checks"] if not c["passed"]]
    assert all(n > 0 for n in verdict["metrics"]["commands_by_program"].values())
    # The products ran on the accelerator: with its commands skipped (almost) nothing is right.
    assert all(right / total < 0.5 for right, total in verdict["metrics"]["host_right_by_program"].values())


def test_a_compiler_for_the_host_core_fails(tmp_path, capsys):
    verdict = _verdict(make_compiler(tmp_path / "r"), tmp_path, capsys, "--count", "2")
    assert not verdict["passed"]
    assert all("issued no accelerator command" in c["detail"] for c in verdict["checks"])
    assert list(verdict["metrics"]["commands_by_program"].values()) == [0, 0]


def test_commands_issued_beside_a_host_computation_do_not_pass(tmp_path, capsys):
    """A compiler that issues an accelerator command but still computes every product on the host core."""
    repo = make_compiler(tmp_path / "r")
    step = repo / "conversion" / "isa_to_llvm" / "__init__.py"
    decoy = 'static void decoy(void) { __asm__ volatile(".insn r 0x7b, 3, 0, x0, x0, x0"); }\n'
    text = step.read_text().replace("void forward(", decoy + "void forward(")
    step.write_text(text.replace("  for (int i = 0; i < M; i++)\n", "  decoy();\n  for (int i = 0; i < M; i++)\n", 1))
    verdict = _verdict(repo, tmp_path, capsys, "--count", "2")
    assert not verdict["passed"]
    assert all("no product row reached a readout" in c["detail"] for c in verdict["checks"]), verdict["checks"]
    metrics = verdict["metrics"]
    assert list(metrics["commands_by_program"].values()) == [1, 1]
    assert not metrics["host_right_by_program"]
    for witness, in metrics["witnesses_by_program"].values():
        assert witness["numerical"] and witness["trace"]["product_readouts"] == 0
