"""The modules of the library, from PyTorch to a checked bundle. Needs PyTorch and model2MLIR."""

from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("m2m")

from merlin.contracts import load_design  # noqa: E402
from merlin.contracts.isa.computations import COMPUTATIONS  # noqa: E402
from merlin.testgen.modules import run_modules  # noqa: E402
from merlin.testgen.modules import known  # noqa: E402
from merlin.testgen.modules.library import EXAMPLES  # noqa: E402
from merlin.testgen.modules.mixes import INPUTS, deal, program  # noqa: E402
from merlin.testgen.modules.pool import full_name  # noqa: E402
from merlin.testgen.modules.sizes import usual  # noqa: E402
from merlin.testgen.modules.suite import with_known_bugs  # noqa: E402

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
    # No block only repeats others. The sweep is there for its shapes.
    assert all(row["only here"] for name, row in result["modules"].items() if name != "matmul_edges")
    assert [name for name, row in result["modules"].items() if len(row["programs"]) > 1] == ["matmul_edges"]
    assert all(row["lowered program equals PyTorch"] for row in result["mixes"].values())
    # Each entry of the pool calls the operator that it is named after.
    assert all({full_name(line.split()[0]) for line in row["recipe"] if line not in INPUTS} <= set(row["operators"])
               for row in result["mixes"].values())
    assert {"array > vector", "memory > vector", "vector > vector", "vector > array", "vector > host", "host > vector"} <= (
        result["hand-offs"].keys())


@pytest.mark.parametrize("seed", range(3))
def test_a_batch_uses_every_operator_of_the_device_once_and_follows_from_its_seed(seed):
    device = {"linear", "relu", "add.Tensor", "exp", "sum.dim_IntList:rows", "cat", "rsqrt", "matmul"}
    host = {"log2", "where.self"}
    recipes = deal(device, host, usual(16), seed)
    used = [line.split()[0] for recipe in recipes.values() for line in recipe if line not in INPUTS]
    assert sorted(used) == sorted(device | host)
    assert recipes == deal(device, host, usual(16), seed) != deal(device, host, usual(16), seed + 1)
    for recipe in recipes.values():
        module, inputs = program(recipe, usual(16))
        assert all(value.isfinite().all() for value in module(*inputs))


def test_no_mix_makes_a_call_with_a_known_bug():
    """The result of conv1d is a transposed matrix, which lerp cannot read."""
    for seed in range(8):
        for recipe in deal({"conv1d", "lerp.Tensor"}, (), usual(16), seed).values():
            module, inputs = program(recipe, usual(16))
            assert known.run(module, *inputs)[1] is None


def test_what_cannot_avoid_a_known_bug_is_left_out(monkeypatch):
    monkeypatch.setattr(known, "BUGS", {"tanh": (lambda operands, options: True, "a reason")})
    assert with_known_bugs(16) == {"gelu_feed_forward": "a reason", "tanh": "a reason"}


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
