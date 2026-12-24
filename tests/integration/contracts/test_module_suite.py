"""The modules of the library, from PyTorch to a checked bundle. Needs PyTorch and model2MLIR."""

from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("m2m")

from merlin.contracts import load_design  # noqa: E402
from merlin.contracts.isa.computations import COMPUTATIONS  # noqa: E402
from merlin.testgen.modules import run_modules  # noqa: E402
from merlin.testgen.modules.library import EXAMPLES  # noqa: E402

DESIGNS = Path(__file__).resolve().parents[3] / "examples/designs"
NEG = {"op": "aten.neg.default", "arguments": {"self": {"operand": 0}}}
TABLE = {"computations": {name: {"whole": []} for name in COMPUTATIONS} | {
            "negf": {"whole": [NEG]}, "mul": {"whole": [{**NEG, "when": {"1": -1}}]}},
         "operators": {"aten.full.default": {"whole": ["fill"], "lowerings": []}}}


@pytest.mark.parametrize("name, missing", [("gemmini", set()), ("mx_gemmini", {"quantize"}), ("atlas", set())])
def test_the_library_tests_every_computation_that_pytorch_can_express(name, missing, tmp_path):
    result = run_modules(load_design(DESIGNS / name / "spec"), tmp_path / "out", TABLE)
    assert result["missing"]["computations"].keys() == missing
    assert len(result["modules"]) < len(EXAMPLES)
    assert not any(row["not in the design"] for row in result["modules"].values())
    programs = {name: one for row in result["modules"].values() for name, one in row["programs"].items()}
    assert all(one["lowered program equals PyTorch"] for one in programs.values())
    above = result["tile"] + 1
    assert programs[f"matmul_edges_n{above}"]["sizes"].items() >= {"m": above - 1, "k": above - 1, "n": above}.items()
    assert sum(len(row["programs"]) > 1 for row in result["modules"].values()) == 1       # only one module sweeps


def test_a_file_adds_a_module(tmp_path):
    (tmp_path / "more.py").write_text(
        "import torch\nfrom merlin.testgen.modules.library import example\n\n\n@example((4, 'width'))\n"
        "class SelfGate(torch.nn.Module):\n    def forward(self, x):\n        return torch.round(x) * x.tanh()\n")
    try:
        result = run_modules(load_design(DESIGNS / "atlas/spec"), tmp_path / "out", TABLE, files=[tmp_path / "more.py"],
                             names=["self_gate"])
    finally:
        EXAMPLES.pop("self_gate", None)
    assert result["modules"]["self_gate"]["not in the design"] == ["roundeven"]
