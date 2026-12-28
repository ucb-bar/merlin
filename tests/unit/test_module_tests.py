"""Source recipes follow the selected product, its availability and its actual tile."""

from copy import deepcopy
from dataclasses import replace

import pytest

from merlin.common.paths import repo_root
from merlin.contracts import load_design
from merlin.testgen.modules.sizes import around
from merlin.testgen.modules.suite import _runs, _users, profiles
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


@pytest.mark.parametrize(("name", "mapping", "size"), [("atlas", "scale", "32x32"), ("mx_gemmini", "vpu_scalar", "32x8")])
def test_the_mappings_of_the_design_select_the_modules(name, mapping, size):
    """A module runs because a mapping needs it, and again at the tile size of that mapping."""
    pytest.importorskip("torch")
    from merlin.testgen.modules.library import EXAMPLES

    design = deepcopy(load_design(repo_root() / "examples/designs" / name / "spec"))
    calls = {"gelu_layer": {"linear", "mul"}, "max_pool": {"max_pool2d"}}
    table = catalog(design)
    users = _users(table, calls)
    assert users[mapping] == ["gelu_layer"] and not any("max_pool" in found for found in users.values())
    available, _ = profiles(design, table)
    product = min(available)
    runs = _runs(["gelu_layer"], users, table, EXAMPLES, available, product)
    assert set(runs) == {"gelu_layer", f"gelu_layer_{size}"}
    others = {f"matmul_edges_{other}" for other in available.keys() - {product}}
    assert set(_runs(["matmul_edges"], users, table, EXAMPLES, available, product)) == {"matmul_edges"} | others
    for other in [key for key, row in table["mappings"].items() if "multiply" in row["operations"]]:
        del design.software["elementwise_mappings"][other]
    assert mapping not in _users(catalog(design), calls)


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
