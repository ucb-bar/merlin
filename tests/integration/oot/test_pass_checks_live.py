"""``rtl-checks --gate pass_results``: every pass of a generated compiler is judged by what the program still computes."""

import json
from pathlib import Path

import pytest

from merlin.oot import cli
from merlin.oot.grading import rtlchecks
from merlin.oot.grading import run as execution
from merlin.oot.repository import hooks, scaffold

DESIGN = Path(__file__).resolve().parents[3] / "examples" / "designs" / "gemmini" / "spec"
#: An agent's pass over the target's own dialect, which no library checker can read.
FENCES = """def run(text):
    head, tail = text.split('    "llvm.inline_asm"()', 1)
    fence = '    "llvm.inline_asm"()' + tail.split("\\n", 1)[0] + "\\n"
    return head + fence + '    "llvm.inline_asm"()' + tail
"""
SHORTER = """def run(text):
    return text.replace("value = 16 : i64", "value = 15 : i64", 1)
"""


def _ready() -> bool:
    try:
        rtlchecks.spike(execution.Tools.find())
    except execution.ToolsMissing:
        return False
    return True


pytestmark = pytest.mark.skipif(not _ready(), reason="needs the RISC-V toolchain and Spike of a Chipyard checkout (set MERLIN_EXT_CHIPYARD)")


@pytest.mark.parametrize("bad", [False, True])
def test_a_pass_at_any_level_is_judged_by_its_effect(tmp_path, capsys, bad):
    repo = tmp_path / "r"
    scaffold.create(repo, target="gemmini", flavor="xdsl", levels=["commands", "isa"], design=DESIGN, input="merlin.placed")
    passes = repo / "dialect/transforms/passes"
    passes.mkdir(exist_ok=True)
    (passes / "fences.py").write_text(FENCES)
    (passes / "mine.py").write_text(SHORTER if bad else "def run(text):\n    return text\n")
    (repo / "dialect/transforms/pipeline.json").write_text(json.dumps({"schema": hooks.PIPELINE_SCHEMA, "passes": [
        {"name": "reuse", "after": "commands", "library": "dense.reuse_operands"},
        {"name": "fences", "after": "isa", "module": "fences"}, {"name": "mine", "after": "isa", "module": "mine"}]}))
    assert cli.main(["rtl-checks", str(repo), "--design", str(DESIGN), "--families", "matmul", "--count", "1", "--seed", "5",
                     "--max-dim", "40", "--gate", "pass_results", "--verdict", "--out", str(tmp_path / "out")]) == 0
    verdict = json.loads(capsys.readouterr().out.splitlines()[-1])
    record = json.loads((tmp_path / "out/passes/passes.json").read_text())
    assert len(record["programs"]) == 4 and list(record["unverified"]) == ([] if bad else ["mine"])
    assert ("passes not verified: mine" in verdict["summary"]) is not bad
    assert [(row["passes"], row["status"]) for row in record["programs"]["matmul_0_40x17x23"]] == [
        (["reuse"], "same"), (["fences"], "same"), (["mine"], "wrong" if bad else "unused")]
    assert verdict["passed"] is not bad and (verdict["decided"]["pass_results"]["failed"] > 0) is bad
