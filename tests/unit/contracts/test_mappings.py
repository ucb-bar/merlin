"""The operations of the ISA view decide which matrix products of the software view a compiler may use."""

from copy import deepcopy
from pathlib import Path

import pytest

from merlin.contracts import load_design
from merlin.contracts.isa.mappings import is_tile, product, readouts
from merlin.contracts.isa.operations import operations, steps

DESIGNS = {name: load_design(Path(__file__).resolve().parents[3] / "examples/designs" / name / "spec")
           for name in ("gemmini", "mx_gemmini", "atlas")}


def without(name, *prefixes):
    design = deepcopy(DESIGNS[name])
    for operation in [operation for operation in design.isa["operations"] if operation.startswith(prefixes)]:
        del design.isa["operations"][operation]
    return design


def tiles(design):
    return [name for name in design.software["mappings"] if is_tile(design, name)]


def offered(design):
    """The parts of each readout."""
    return {name: {part for part in ("bias_preload", "relu_after_narrow") if part in binding}
            for name, binding in readouts(design, "matmul").items()}


@pytest.mark.parametrize("design", DESIGNS.values(), ids=DESIGNS)
def test_operations_do_every_mapping_of_a_bundled_design_with_the_same_numbers(design):
    assert tiles(design) == [*design.software["mappings"]]
    for name, mapping in design.software["mappings"].items():
        reduction = design.numerics["reductions"][mapping["reduction"]]
        numbers = design.numerics["products"][operations(design.isa)[product(design, name)]["product"]]
        assert numbers["total"] == reduction["accumulator"]
        if (partial := design.numerics["formats"].get(reduction["partial_sum"], {})).get("kind") == "signed_integer":
            assert numbers["sums"] == [partial["bits"]]
        assert readouts(design, name) == design.software.get("readout_bindings", {}).get(name, {})


@pytest.mark.parametrize("gone, expected", [
    (["store_scaled"], {"raw": {"bias_preload"}}),
    (["store_sum"], {"scaled": {"relu_after_narrow"}}),
    (["store_scaled_relu"], {"raw": {"bias_preload"}, "scaled": set()}),
    (["load_accumulator"], {"raw": set(), "scaled": {"relu_after_narrow"}}),
    (["move_in"], {}),
    (["tile_matmul"], {}),
], ids=lambda value: value[0] if isinstance(value, list) else "")
def test_the_readouts_of_a_product_follow_the_operations(gone, expected):
    assert offered(without("gemmini", *gone)) == expected


def test_an_operation_has_to_take_the_tile_as_the_mapping_gives_it():
    turned, small, narrow = without("gemmini", "tile_matmul_resident"), deepcopy(DESIGNS["gemmini"]), deepcopy(DESIGNS["gemmini"])
    del turned.isa["operations"]["tile_matmul"], turned.isa["operations"]["tile_matmul_transposed_a"]
    for name, operation in small.isa["operations"].items():
        if name.startswith("tile_matmul"):
            operation["limits"]["MESH_DIM"] = ["m * 2", "n * 2", "k * 2"]
            narrow.isa["operations"][name]["formats"] = [{"a": "int8", "b": "int8", "c": "int16"}]
    for design in (turned, small, narrow):
        assert any(steps(operation) == ["matmul"] for operation in design.isa["operations"].values())
        assert not offered(design)


@pytest.mark.parametrize("name, gone, left", [
    ("atlas", "mxu1_matmul", ["mxu0_matmul"]), ("atlas", "mxu", []), ("mx_gemmini", "loop_matmul", [])])
def test_a_tile_follows_the_operations(name, gone, left):
    assert tiles(without(name, gone)) == left


def test_a_design_without_operations_offers_no_product():
    design = deepcopy(DESIGNS["gemmini"])
    del design.isa["operations"]
    assert not tiles(design) and not offered(design)
