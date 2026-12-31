"""Source recipes follow the selected product, its availability and its actual tile."""

from dataclasses import replace

import pytest

from merlin.common.paths import repo_root
from merlin.contracts import load_design
from merlin.testgen.modules.sizes import around
from merlin.testgen.modules.suite import _coverage, profiles
from merlin.testgen.qualification.operations import catalog
from merlin.testgen.workload.study_geometry import AXES, landmarks
from tests.assertions import raises


@pytest.mark.parametrize("name", ["gemmini", "atlas", "mx_gemmini"])
def test_product_recipes_survive_renaming(monkeypatch, name):
    monkeypatch.delenv("MERLIN_EXCLUDE_HW_CTRL", raising=False)
    design = load_design(repo_root() / "examples/designs" / name / "spec")
    views = ("software", "numerics", "configuration", "isa", "application")
    renamed = replace(design, **{v: dict(getattr(design, v), target="laboratory") for v in views})
    table = catalog(renamed)
    usable, missing = profiles(renamed, table)
    assert usable and (usable, missing) == profiles(design, catalog(design))
    for key, recipe in usable.items():
        assert recipe["mkn"] == list(table["mappings"][key]["geometry"])


def test_unimplemented_formats_and_forbidden_products_are_visible(monkeypatch):
    design = load_design(repo_root() / "examples/designs/mx_gemmini/spec")
    table = catalog(design)
    monkeypatch.delenv("MERLIN_EXCLUDE_HW_CTRL", raising=False)
    usable, missing = profiles(design, table)
    assert usable["projection"]["mkn"] == [16, 32, 16]
    assert "no source module recipe" in missing["matmul_fp4"]
    monkeypatch.setenv("MERLIN_EXCLUDE_HW_CTRL", "1")
    usable, missing = profiles(design, table)
    assert not usable
    assert "excluded by compiler policy" in missing["projection"]


def test_each_axis_covers_its_own_boundaries():
    mkn = (3, 16, 7)
    cases = around(mkn)
    assert tuple(cases["3x16x7"].values()) == mkn
    for axis, extent in zip(AXES, mkn, strict=True):
        assert {row[axis] for row in cases.values()} == set(landmarks(extent))


def test_extension_registration_is_local_and_rejects_duplicates(tmp_path):
    pytest.importorskip("torch")
    from merlin.testgen.modules.library import registry

    extension = tmp_path / "extra.py"
    extension.write_text(
        "from merlin.testgen.modules.library import example\n"
        "from torch import nn\n"
        "@example(('width',))\n"
        "class MyLayer(nn.Identity): pass\n"
    )
    assert "my_layer" in registry([extension])
    with raises(ValueError, contains="two modules with the name my_layer"):
        registry([extension, extension])
    assert "my_layer" not in registry([])


def test_every_mapping_has_a_status_and_a_reason():
    checked = [("m", {"placements": {"used": 1}, "candidates": ["used", "passed_over"], "excluded_forms": {"foreign": ["f"]}})]
    names = ["used", "passed_over", "left_out", "foreign", "not_found", "no_format"]
    report = _coverage(names, {"no_format": "no recipe"}, checked, {"left_out": "no legal region"})
    assert {name: (row["status"], row["modules"]) for name, row in report.items()} == {
        "used": ("placed", ["m"]), "passed_over": ("offered", ["m"]), "left_out": ("untested", []),
        "foreign": ("untested", []), "not_found": ("untested", []), "no_format": ("excluded", [])}
    assert [report[name]["reason"] for name in ("left_out", "foreign", "no_format")] == [
        "no legal region", "the compiler repository does not accept f", "no recipe"]


def test_a_product_gets_only_numbers_that_it_admits():
    torch = pytest.importorskip("torch")
    from torch import nn

    from merlin.testgen.modules.formats import Formats, native

    class Batched(nn.Module):
        def forward(self, x, y):
            return torch.bmm(x, y)

    codes = torch.tensor([0, 7, 8, 126, 135, 136], dtype=torch.uint8).view(torch.float8_e4m3fn)
    formats = Formats("f8E4M3FN", "bf16", admitted=((0, 0), (8, 126), (136, 254)))
    _, inputs = native(Batched(), (codes.float().reshape(1, 2, 3), codes.float().reshape(1, 3, 2)), formats)
    assert [value.flatten().view(torch.uint8).tolist() for value in inputs] == [[0, 0, 8, 126, 0, 136]] * 2


@pytest.mark.parametrize("name", ["relu_feed_forward", "inverted_residual"])
def test_the_layers_show_in_the_sum_with_the_input(name):
    """An error in a layer cannot hide in the residual."""
    pytest.importorskip("torch")
    pytest.importorskip("m2m.workload")
    from merlin.testgen.modules.library import build

    params = {"names": [name], "mkn": [32, 32, 32], "formats": {"operand": "f8E4M3FN", "vector": "bf16"}, "sweep": False}
    program, = build(params, seed=11)
    result = program.module(*program.inputs).float()
    assert (result - program.inputs[0].float()).norm() > result.norm() / 2


def test_seed_is_independent_of_module_selection():
    torch = pytest.importorskip("torch")
    pytest.importorskip("m2m.workload")
    from merlin.testgen.modules.library import build

    params = {"mkn": [3, 8, 5], "formats": {"operand": "i8", "vector": "i32"}, "sweep": False}
    seed = torch.get_rng_state()
    one, = build(dict(params, names=["matmul_edges"]), seed=11)
    _, two = build(dict(params, names=["gelu_layer", "matmul_edges"]), seed=11)
    assert torch.equal(seed, torch.get_rng_state())
    assert one.inputs[0].shape == (3, 8)
    assert torch.equal(one.inputs[0], two.inputs[0])
    result = one.module(*one.inputs)
    assert result.shape == (3, 5)
    assert torch.equal(result, two.module(*two.inputs))
