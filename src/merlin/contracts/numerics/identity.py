"""Freeze numerical references and tile representations for TestGen and CCA."""

from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING

from merlin.common.digest import canonical_sha256

from ..views import Record
from .continuation import order

if TYPE_CHECKING:
    from ..dialects.virtual import VirtualTileSignature
    from ..model import Design


def supports_product_mode(numerics: Record, mode: Record) -> bool:
    """A selected conversion consumes the stored accumulator before any post-operation."""
    reduction = numerics["reductions"].get(mode["reduction"])
    if reduction is None:
        return False
    if mode["readout"] is not None:
        readout = numerics.get("readouts", {}).get(mode["readout"])
        if readout is None or readout.get("input") != reduction["accumulator"]:
            return False
    return mode["post"] is None or mode["post"] in numerics.get("elementwise", {})


def product_contract(design: Design, name: str, tile: VirtualTileSignature | None) -> Record:
    """A reduction name alone does not identify its referenced arithmetic or operand layout."""
    nums = design.numerics
    mapping = design.software["mappings"][name]
    rule = nums["reductions"][mapping["reduction"]]
    formats = {role: nums["formats"][rule[role]] for role in ("operand", "partial_sum", "accumulator", "result")}
    functions = {role: nums["functions"][rule[role]] for role in ("mac", "add", "readout") if rule.get(role)}
    policy = design.reduction_policy(name)
    fold = order(tile, policy, nums.get("policy", {}))
    return {
        **({"reduction_order": fold.record()} if fold else {}),
        "formats": formats, "functions": functions, "policy": policy,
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
    from ..kernels import identity, kernels

    rows: dict[str, Record] = {}
    if design.software.get("mappings"):
        tiles = virtual_tile_signatures(design)
        for name in design.software["mappings"]:
            contract = product_contract(design, name, tiles.get(name))
            rows[name] = {"semantics_sha256": canonical_sha256(contract), "tensor_abi": contract["tensor_abi"]}
            if "reduction_order" in contract:
                rows[name]["reduction_order"] = contract["reduction_order"]
    for name in design.software.get("elementwise_mappings", {}):
        rows[name] = {"semantics_sha256": canonical_sha256(lane_contract(design, name))}
    for kernel in kernels(design):
        eq = kernel.equation
        rows[kernel.name] = {
            "semantics_sha256": (canonical_sha256([identity(eq), kernel.record()["writeback"], kernel.record().get("program")])
                                 if kernel.writeback else identity(eq)),
            "instruction_form": kernel.instruction,
            "operation": eq.op,
            "input_shapes": [list(t.shape) for t in eq.inputs],
            "output_shape": list(eq.output.tensor.shape),
            "input_policies": list(eq.input_policies),
            "numerical_policy": eq.numerical_policy,
            "input_types": [t.dtype for t in eq.inputs],
            "output_type": eq.output.tensor.dtype,
        }
    return rows
