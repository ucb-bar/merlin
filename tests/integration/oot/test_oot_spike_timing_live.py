"""``merlin oot run --engine spike-timing`` on the real Annotated Spike build.

Skipped unless the toolchain (``MERLIN_EXT_CHIPYARD``) and a spike-timing build
(``MERLIN_EXT_SPIKE_TIMING``: ``spike``, ``libtiming_provider.so``, ``model.json``,
``libgemmini.so``) are found, in the environment or ``.env``. About a second.
"""

import json
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "unit" / "oot"))
from gemmini_fixture import make_gemmini_compiler  # noqa: E402
from oot_fixtures import make_compiler  # noqa: E402

from merlin.oot import engines  # noqa: E402
from merlin.oot.grading import run as execution  # noqa: E402


def _available() -> bool:
    try:
        tools = execution.Tools.find()
        engines.engine("spike-timing", "gemmini").files()
    except execution.ToolsMissing:
        return False
    return (tools.bin / "riscv64-unknown-elf-objdump").is_file()


pytestmark = pytest.mark.skipif(not _available(), reason="needs the RISC-V toolchain (set MERLIN_EXT_CHIPYARD) and the spike-timing build (set MERLIN_EXT_SPIKE_TIMING)")


def _compiler(root: Path, cheat: str | None = None) -> Path:
    repo = make_compiler(root, cheat=cheat)
    raw = json.loads((repo / "merlin-oot.json").read_text())
    raw["accepts"] = ["matmul", "matmul_bias"]
    (repo / "merlin-oot.json").write_text(json.dumps(raw))
    return repo


def test_a_correct_compiler_gets_estimated_cycles(tmp_path):
    report = execution.run(_compiler(tmp_path / "r"), engine="spike-timing", count=2, seed=5, max_dim=12,
                           out=tmp_path / "out", timeout_s=120)  # fmt: skip
    verdict = execution.verdict(report)
    assert verdict["passed"], verdict["checks"]
    assert verdict["metrics"]["fidelity"] == "cycle-approx"
    for result in report.results:
        profile = result.profile
        assert profile["timing_complete"] and profile["estimated_cycles"] == result.cycles > 0
        assert profile["engine_qualification"] == "not_established"
        assert profile["busy_cycles"]["cpu.issue"] > 0 and profile["instruction_classes"]["cpu.load"] > 0
        assert Path(profile["report"]).is_file()
        # The window is forward() alone, not the whole run.
        assert profile["instructions"] < json.loads(Path(profile["report"]).read_text())["instructions"]


def test_wrong_numbers_fail_on_spike_timing(tmp_path):
    report = execution.run(_compiler(tmp_path / "r", "wrong"), engine="spike-timing", count=1, seed=5, max_dim=12,
                           out=tmp_path / "out", timeout_s=120)  # fmt: skip
    (result,) = report.results
    assert not result.passed and "output elements wrong" in result.detail


@pytest.mark.skipif(shutil.which("codex") is None, reason="the agent's compiles run under codex sandbox")
@pytest.mark.parametrize("configures, decision", [("0", "keep"), ("60", "drop"), ("30", "no_change"), ("29", "too_close")])
def test_an_agent_can_test_whether_a_pass_earns_its_place(tmp_path, monkeypatch, configures, decision):
    """The compiler configures the array 30 times per tile; the pass under test changes how often."""
    from merlin.agent.nodes.tools import TOOLS
    from merlin.agent.nodes.tools.broker import Broker

    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setenv("MERLIN_AGENT_SCRATCH", str(scratch))
    repo = make_gemmini_compiler(tmp_path / "r")
    manifest = json.loads((repo / "merlin-oot.json").read_text())
    (repo / "merlin-oot.json").write_text(json.dumps({**manifest, "accepts": ["matmul"]}))

    emitter = repo / "conversion/isa_to_llvm/__init__.py"
    text = emitter.read_text()
    tile = "      for (int k0 = 0; k0 < k; k0 += DIM) {\n"
    for old, new in (
        (tile, tile + "        for (int c = 0; c < CONFIGURES; c++) "
                      "ROCC(0, (ONE << 32) | (1ull << 16) | (1ull << 2), 1ull << 48);\n"),
        ('{shape = "%s"} : () -> ()\\n\' % shape',
         '{shape = "%s", configures = "%s"} : () -> ()\\n\' % (shape, read_attribute(text, "configures") or 30)'),
        ('.replace("@FORWARD@"', '.replace("CONFIGURES", read_attribute(text, "configures")).replace("@FORWARD@"'),
    ):
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    emitter.write_text(text)
    (repo / "dialect/transforms/passes/configure.py").write_text(
        f"def run(text):\n    return text.replace('{{shape', '{{configures = \"{configures}\", shape')\n")
    (repo / "dialect/transforms/pipeline.json").write_text(json.dumps(
        {"schema": "merlin.oot.pipeline", "passes": [{"name": "configure", "module": "configure", "after": "isa"}]}))

    monkeypatch.chdir(repo)  # as the broker's server runs
    broker = Broker([TOOLS["ablation"]], repo, [], None, scratch=scratch)
    reply, error = broker.call("oot_compare", {"without": "configure", "count": 2, "max_dim": 32})
    assert not error, reply
    found = json.loads(reply)
    assert found["decision"] == decision, found
    assert found["fidelity"] == "cycle-approx" and len(found["cycles"]) == 2
    assert "configure" in (repo / "dialect/transforms/pipeline.json").read_text()  # the workspace is untouched
    reply, error = broker.call("oot_compare", {"without": "nope"})
    assert error and "the repository declares configure" in reply
