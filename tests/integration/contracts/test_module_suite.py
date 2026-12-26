"""The modules of the library, from PyTorch to a checked bundle. Needs PyTorch and model2MLIR."""

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("m2m")

from merlin.contracts import load_design  # noqa: E402
from merlin.contracts.isa.computations import COMPUTATIONS  # noqa: E402
from merlin.testgen.modules import run_modules  # noqa: E402
from merlin.testgen.modules import known  # noqa: E402
from merlin.testgen.modules.dependencies import DEPENDENCIES  # noqa: E402
from merlin.testgen.modules.formats import Formats, native  # noqa: E402
from merlin.testgen.modules.library import EXAMPLES  # noqa: E402
from merlin.testgen.modules.mixes import INPUTS, _steady, deal, program  # noqa: E402
from merlin.testgen.modules.pool import full_name  # noqa: E402
from merlin.testgen.modules.sizes import usual  # noqa: E402
from merlin.testgen.modules.suite import left_out  # noqa: E402

INTEGERS, FLOATS = Formats("i8", "i32"), Formats("f8E4M3FN", "bf16")
DESIGNS = Path(__file__).resolve().parents[3] / "examples/designs"
NEG = {"op": "aten.neg.default", "arguments": {"self": {"operand": 0}}}
TABLE = {"computations": {name: {"whole": []} for name in COMPUTATIONS} | {
            "negf": {"whole": [NEG]}, "mul": {"whole": [{**NEG, "when": {"1": -1}}]}},
         "operators": {"aten.full.default": {"whole": ["fill"], "lowerings": []}}}


@pytest.mark.parametrize("name", ["gemmini", "mx_gemmini", "atlas"])
def test_a_design_gets_every_module_in_its_own_formats(name, tmp_path):
    result = run_modules(load_design(DESIGNS / name / "spec"), tmp_path / "out", TABLE)
    assert not any(row["on the host"] for row in result["mixes"].values())
    assert {*result["modules"]} | {*result["left out"]} >= {*EXAMPLES}
    assert not any("needs the host" in result["left out"].get(name, "") for name in EXAMPLES)
    assert not any(kind.startswith("a tensor of f32") for name in ("matmul_edges", "relu_feed_forward")
                   for kind in result["modules"][name]["on the host"])
    programs = {name: one for row in result["modules"].values() for name, one in row["programs"].items()}
    assert all(one["lowered program equals PyTorch"] for one in programs.values())
    assert all(row["lowered program equals PyTorch"] for kind in ("mixes", "moves", "appended", "memory_strain") for row in result[kind].values())
    assert not any(row["on the host"] for kind in ("moves", "appended") for row in result[kind].values())
    movements = result["moves"]["moves"]["recipe"]["movements"]
    assert all({kind for kind, tests in result["movement between compute steps"][name].items() if "moves" in tests} == {*DEPENDENCIES}
               for name in movements)
    assert result["appended"] and all({*result["appended"]} <= {*result["movement between compute steps"][name]["read after write"]}
                                      for name in movements)
    assert all(max(one["share"] for one in needs.values()) > 1 for needs in result["share of the memories"].values())
    assert [name for name, row in result["modules"].items() if len(row["programs"]) > 1] == ["matmul_edges"]
    # Each entry of the pool calls the operator that it is named after.
    assert all({full_name(line.split()[0]) for line in row["recipe"] if line not in INPUTS} <= set(row["operators"])
               for row in result["mixes"].values())


@pytest.mark.parametrize("formats, operand, vector", [(INTEGERS, torch.int8, torch.int32),
                                                      (FLOATS, torch.float8_e4m3fn, torch.bfloat16)])
def test_what_is_only_multiplied_is_stored_in_the_format_that_the_array_multiplies(formats, operand, vector):
    class Twice(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer, self.offset = torch.nn.Linear(4, 4), torch.nn.Parameter(torch.randn(4))

        def forward(self, x, other):
            return self.layer(x) @ other.t() + self.offset.sum(), other + self.offset

    module, (x, other) = native(Twice().eval(), (torch.randn(4, 4), torch.randn(4, 4)), formats)
    layer = module.module.layer
    assert (x.dtype, layer.weight.dtype, layer.bias.dtype) == (operand, operand, vector)
    assert (other.dtype, module.module.offset.dtype) == (vector, vector)        # these are added, too
    assert {value.dtype for value in module(x, other)} == {vector}


def test_a_design_that_stores_int8_gets_a_quantized_network():
    """A product keeps its int32 sums until the bias and relu are done. Then its largest number becomes 127."""
    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = torch.nn.Linear(8, 8)

        def forward(self, x):
            hidden = torch.relu(self.layer(x))
            return hidden, hidden + x

    network, (x,) = native(Layer().eval(), (torch.randn(4, 8),), Formats("i8", "i32", "i8"))
    layer = network.module.layer
    hidden, total = network(x)
    assert {value.dtype for value in (x, layer.weight, hidden, total)} == {torch.int8} and layer.bias.dtype == torch.int32
    exact = torch.relu(x.int() @ layer.weight.int().t() + layer.bias).float()
    assert torch.equal(hidden, torch.round(exact * (127 / float(exact.max()))).to(torch.int8))
    assert total.int().abs().max() == 127


@pytest.mark.parametrize("seed", range(3))
def test_a_batch_uses_every_operator_once_and_follows_from_its_seed(seed):
    operators = {"linear", "relu", "add.Tensor", "exp", "sum.dim_IntList:rows", "cat", "rsqrt", "matmul"}
    recipes = deal(operators, usual(16), FLOATS, seed)
    used = [line.split()[0] for recipe in recipes.values() for line in recipe if line not in INPUTS]
    assert sorted(used) == sorted(operators)
    assert recipes == deal(operators, usual(16), FLOATS, seed) != deal(operators, usual(16), FLOATS, seed + 1)
    for recipe in recipes.values():
        module, inputs = program(recipe, usual(16), FLOATS)
        assert all(value.isfinite().all() for value in module(*inputs))


def test_no_mix_has_a_result_that_rounding_decides():
    """At 1000, the next BF16 number is 4 further, which can turn a sine around."""
    small, large = torch.ones(8, 16, dtype=torch.bfloat16), torch.full((8, 16), 1000, dtype=torch.bfloat16)
    assert _steady("sin", (small,), small.sin(), 16, FLOATS)
    assert not _steady("sin", (large,), large.sin(), 16, FLOATS)
    small[0, 0] = 2.0**-10      # a matrix product with this result could as well have given 0
    assert _steady("reciprocal", (small,), 1 / small, 16, FLOATS) and not _steady("reciprocal", (small,), 1 / small, 16, FLOATS, {0})


def test_no_mix_makes_a_call_with_a_known_bug():
    """The result of conv1d is a transposed matrix, which lerp cannot read."""
    for seed in range(8):
        for recipe in deal({"conv1d", "lerp.Tensor"}, usual(16), FLOATS, seed).values():
            module, inputs = program(recipe, usual(16), FLOATS)
            assert known.run(module, *inputs)[1] is None


def test_what_cannot_avoid_a_known_bug_is_left_out(monkeypatch):
    monkeypatch.setattr(known, "BUGS", {"tanh": (lambda operands, options: True, "a reason")})
    assert {name for name, why in left_out(EXAMPLES, 16, FLOATS).items() if why == "a reason"} == {"gelu_layer", "tanh"}


def test_a_file_adds_a_module(tmp_path):
    (tmp_path / "more.py").write_text(
        "import torch\nfrom merlin.testgen.modules.library import example\n\n\n@example((4, 'width'))\n"
        "class SelfGate(torch.nn.Module):\n    def forward(self, x):\n        return torch.round(x) * x.tanh()\n")
    try:
        result = run_modules(load_design(DESIGNS / "atlas/spec"), tmp_path / "out", TABLE, files=[tmp_path / "more.py"],
                             names=["self_gate"])
    finally:
        EXAMPLES.pop("self_gate", None)
    assert result["modules"]["self_gate"]["on the host"] == ["roundeven"]
