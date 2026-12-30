"""``merlin oot spec-test`` on the RTL: the Gemmini spec matches, and wrong specs do not."""

import copy
from pathlib import Path

import pytest

from merlin.contracts import load_design
from merlin.contracts.isa.operands import commands
from merlin.oot import spec_test
from merlin.oot.engines import ToolsMissing, select
from merlin.runtime.toolchain import Tools

SPEC = Path(__file__).resolve().parents[3] / "examples/designs/gemmini/spec"


def _ready():
    try:
        Tools.find()
        select("gemmini", fidelity="cycle-accurate")
    except ToolsMissing:
        return False
    return True


pytestmark = pytest.mark.skipif(not _ready(), reason="needs the RISC-V toolchain (set MERLIN_EXT_CHIPYARD) and a simulator of "
                                "examples/designs/gemmini/sims/cycle-accurate.json")


def test_every_described_command_matches_the_rtl(tmp_path):
    results = spec_test.run(load_design(SPEC), "gemmini", tmp_path, each=2, only="^((?! with ).)*$")
    assert len(results) == 38 and all(r.passed for r in results), "\n".join(spec_test.report(results))


@pytest.mark.parametrize("command, path, wrong, only", [
    ("COMPUTE_PRELOADED.compute", ["cases", 0, "writes", 0, "stride"], 1, r"^COMPUTE_PRELOADED[^ ]*$"),
    ("COMPUTE_PRELOADED.compute", ["cases", 0, "writes", 0, "accumulate"], 0, "^COMPUTE_PRELOADED.*destination_accumulate"),
    ("MVOUT.mvout", ["cases", 4, "reads", 0, "block_stride"], 32, r"^MVOUT[^ ]* .move.$"),
    ("CONFIG.store", ["cases", 1, "when"], [[["this", "pool_stride"], False]], "^MVOUT.*pool_size"),
])  # fmt: skip
def test_a_wrong_spec_disagrees_with_the_rtl(tmp_path, command, path, wrong, only):
    design = copy.deepcopy(load_design(SPEC))
    node = next(form for key, _, _, form in commands(design.isa) if key == command)
    for part in path[:-1]:
        node = node[part]
    node[path[-1]] = wrong
    results = spec_test.run(design, "gemmini", tmp_path, each=4, only=only)
    assert results and not all(r.passed for r in results)


def test_the_rtl_contradicts_every_false_fact(tmp_path):
    """Each fact of the spec, changed on purpose. Only a limit on what the spec describes may be more than the RTL needs."""
    found = spec_test.alterations(load_design(SPEC), "gemmini", tmp_path, each=2)
    assert sum(outcome == "noticed" for _, outcome in found) > 100
    assert [what for what, outcome in found if outcome == "also right" and ": without " not in what] == []
