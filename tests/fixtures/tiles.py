"""One test parameter for each tile the public interface can bind."""

from pathlib import Path

import pytest

from merlin.contracts.structure import component_specs
from merlin.contracts import load_design
from merlin.contracts.dialects.virtual import virtual_tile_signatures


def tile_mappings():
    designs = Path(__file__).resolve().parents[2] / "examples/designs"
    for spec in component_specs(designs):
        design = load_design(spec)
        for mapping in virtual_tile_signatures(design):
            yield pytest.param(design, mapping, id=f"{design.name}-{mapping}")
