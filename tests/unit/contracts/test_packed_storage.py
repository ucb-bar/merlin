"""Check stored index bytes, decoder widths, auxiliary planes and physical panel footprints separately."""

import json
from dataclasses import replace
from itertools import product
from math import prod

import pytest

from merlin.contracts import load_design
from merlin.contracts.dialects.virtual import (
    virtual_tile_signatures,
    with_tile_reduction,
)
from merlin.contracts.hardware.windows import ResultPanels
from merlin.contracts.numerics.blocks import PackedLayout
from merlin.contracts.numerics.packed_storage import launch_storage


@pytest.fixture
def design():
    return load_design("examples/designs/mx_gemmini/spec")


def test_plane_bytes_from_enumerated_codes_and_physical_addresses():
    for rows, columns, density, axis in product((1, 3, 8, 21), (1, 5, 16, 25), (1, 2, 4, 8), ("rows", "columns")):
        layout = PackedLayout(activation=axis, weight=axis)
        pitch = columns if axis == "rows" else (columns + density - 1) // density
        offsets = {layout.offset("activation", i, j, pitch=pitch, density=density)
                   for i, j in product(range(rows), range(columns))}
        assert len(offsets) == rows * columns
        assert layout.storage("activation", rows, columns, density) == max(p for p, _ in offsets) + 1

    # Independent enumeration of a nonsquare panel with a partial final row and column.
    layout = ResultPanels(rows=6, columns=5, rows_per_word=3)
    for m, n in product(range(1, 17), range(1, 23)):
        addresses = {(i // 6 * ((n + 4) // 5) + j // 5) * 2 + i % 6 // 3
                     for i, j in product(range(m), range(n))}
        assert layout.words(m, n) == max(addresses) + 1


@pytest.mark.parametrize(("name", "depth"), [
    ("projection", 32), ("matmul_fp4", 32), ("matmul_fp4", 96), ("matmul_fp6_lut", 32), ("matmul_fp6_lut", 64),
])
def test_scales_and_tables_do_not_inflate_the_operand_store(design, name, depth):
    if depth != 32:
        design, names = with_tile_reduction(design, [name], depth)
        name = names[name]
    sig = virtual_tile_signatures(design)[name]
    footprint = design.tile_storage(name)
    launch = footprint["launch"]
    assert launch["fits"] and launch["mnk"] == list(sig.mnk)
    assert launch["operand_rows"] == 64 * depth // 32
    for key, shape in zip(("activation", "weight"), sig.shapes[:2], strict=True):
        plane = launch[key]
        assert plane["virtual_bytes"] == prod(shape)
        assert plane["codes"] == 16 * depth
        assert plane["scales"] == (16 if name == "projection" else 32) * (depth // 32)
        assert plane["native_tables"] == (24 if sig.codebook else 0)
        assert plane["virtual_tables"] == (192 if sig.codebook else 0)
    if name == "projection":
        assert footprint["bytes"] == {"scratchpad": 512, "accumulator": 512}
        assert launch["result_reserved_bytes"] == 1024
        assert "incomplete scale group" in launch_storage(design, name, (16, 16, 16))["reasons"]
    else:
        assert footprint["bytes"] == {"scratchpad": 32 * depth, "accumulator": 2048}
        assert launch["result_reserved_bytes"] == 2048


def test_controller_counter_and_result_half_are_independent(design):
    # Native host picker uses M*N/64. Shared-address quadrants leave gaps when J is odd.
    shape = (544, 16, 32)
    report = launch_storage(design, "projection", shape)
    assert 544 * 16 // 64 == 136 and report["result_rows"] == 272
    assert report["reasons"] == ["accumulator half"]
    design.software["mappings"]["projection"]["tile"] = [544, 16, 16]
    assert "projection" not in virtual_tile_signatures(design)
    report = launch_storage(design, "projection", (16, 16, 8192))
    assert report["scale_rows"] == 256 and "scale row counter" in report["reasons"]


def test_renamed_physical_store(design):
    for view in (design.software, design.isa):
        renamed = json.loads(json.dumps(view).replace('"scratchpad"', '"local"'))
        view.clear()
        view.update(renamed)
    design.validate()
    assert "matmul_fp6_lut" in virtual_tile_signatures(design)
    assert design.tile_storage("matmul_fp6_lut")["bytes"]["local"] == 1024


@pytest.mark.parametrize(("index", "key", "bad"), [
    (0, "stored_bits_per_element", 16), (0, "elements_per_byte", 8), (0, "decoder_meshes", []),
    (1, "stored_bits_per_element", 4.0), (1, "native_codebook", None), (1, "codebook_entries", 32),
    (2, "config_code", 1), (2, "name", "fp8"), (2, "decoder_meshes", [16, 0]), (2, "payload_kind", "other"),
])
def test_bad_serialized_packing_fails_before_admission(design, index, key, bad):
    design.numerics["policy"]["projection_formats"][index][key] = bad
    with pytest.raises(ValueError):
        design.validate()
    assert not virtual_tile_signatures(design)


def test_constraints_also_apply_to_direct_authoring():
    from examples.designs.mx_gemmini.spec.nums import FP8_SINGLE

    for field, value in (("config_code", True), ("config_code", -1), ("name", ""), ("packing", None),
                         ("decoder_meshes", (16, 16)), ("decoder_meshes", (0,))):
        with pytest.raises(ValueError):
            replace(FP8_SINGLE, **{field: value})


def test_folded_stores_need_complete_column_panels(design):
    from examples.designs.mx_gemmini.spec.config import MxGemminiConfig

    config = MxGemminiConfig(8)
    platform = design.software["configuration"]
    platform.update(mesh_dim=config.dim, native_projection=config.windows.projection(8, 2, multiple_of_eight=True))
    assert config.accumulator.row_bytes == 128
    launch = launch_storage(design, "matmul_fp4", (16, 32, 32))
    assert launch["fits"] and launch["result_rows"] == 8
    assert launch_storage(design, "matmul_fp4", (16, 16, 32))["reasons"] == ["incomplete result panel"]
    assert launch_storage(design, "projection", (8, 16, 32))["reasons"] == ["incomplete result panel"]
    assert launch_storage(design, "projection", (8, 24, 32))["fits"]
