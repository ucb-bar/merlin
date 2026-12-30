"""Freeze numerical references and tile representations for TestGen and CCA."""

from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING

from merlin.common.digest import canonical_sha256

from ..views import Record

if TYPE_CHECKING:
    from ..dialects.virtual import VirtualTileSignature
    from ..model import Design


def product_contract(design: Design, name: str, tile: VirtualTileSignature | None) -> Record:
    """A reduction name alone does not identify its referenced arithmetic or operand layout."""
    nums = design.numerics
    mapping = design.software["mappings"][name]
    rule = nums["reductions"][mapping["reduction"]]
    formats = {role: nums["formats"][rule[role]] for role in ("operand", "partial_sum", "accumulator", "result")}
    functions = {role: nums["functions"][rule[role]] for role in ("mac", "add", "readout") if rule.get(role)}
    return {
        "formats": formats, "functions": functions, "policy": design.reduction_policy(name),
        "operation": mapping["operation"], "result": mapping["result"],
        "tile": mapping["tile"], "indexing": mapping.get("indexing"),
        "transpose_weights": mapping["transpose_weights"],
        "tensor_abi": {**asdict(tile), "mnk": list(tile.mnk),
                       "lane_precision": [list(lane) for lane in tile.lane_precision],
                       "shapes": [list(shape) for shape in tile.shapes]} if tile else None,
    }


def lane_contract(design: Design, name: str) -> Record:
    """Include lookup digests and the bodies of referenced functions, including conversions."""
    nums = design.numerics
    mapping = design.software["elementwise_mappings"][name]
    rule = nums["elementwise"][mapping["semantics"]]
    return {
        "rule": rule, "columns": mapping.get("columns"),
        "formats": {role: nums["formats"][rule[role]] for role in ("format", "output") if role in rule},
        "function": nums["functions"][rule["function"]] if "function" in rule else None,
    }


def contracts(design: Design) -> dict[str, Record]:
    """A compact receipt per mapping, including the logical and packed shapes when resolved."""
    from ..dialects.virtual import virtual_tile_signatures

    rows: dict[str, Record] = {}
    if design.software.get("mappings"):
        tiles = virtual_tile_signatures(design)
        for name in design.software["mappings"]:
            contract = product_contract(design, name, tiles.get(name))
            rows[name] = {"semantics_sha256": canonical_sha256(contract), "tensor_abi": contract["tensor_abi"]}
    for name in design.software.get("elementwise_mappings", {}):
        rows[name] = {"semantics_sha256": canonical_sha256(lane_contract(design, name))}
    return rows
