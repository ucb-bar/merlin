"""Link host/device projections to their source dot witnesses and guarded row equations."""

import json
from pathlib import Path

from merlin.common.digest import sha256_file
from merlin.compiler.discovery.finite_projection import operand_program
from merlin.compiler.frontend import ir
from merlin.testgen.eqsat import generate


def _row_choices(design, directory: Path, source: Path, plan: dict):
    from merlin.testgen.quantization.row_pair import read_row_case

    choices = directory / "choices"
    if (directory / "rows.json").is_file() and (choices / "report.json").is_file():
        case = read_row_case(directory)
        if case["mapping"] == plan["mapping"]:
            if (directory / "tiles.mlir").read_text() != source.read_text():
                raise ValueError(
                    "frozen row capsule differs from its discovered source projection"
                )
            return choices, json.loads((choices / "report.json").read_text())
    choices = source.parent / "choices"
    report = generate(
        design, choices, mapping=plan["mapping"], program=source, rule="tile-rows"
    )
    return choices, report


def projection_evidence(design, module, report, directory: Path, store) -> list[dict]:
    dot_indices = {
        (w["mapping"], w["root"]): i
        for i, w in enumerate(report.get("conditional_candidates", ()))
    }
    entries = []
    for section in ("conditional_row_plans", "conditional_tile_slices"):
        for i, plan in enumerate(report.get(section, ())):
            rows = section == "conditional_row_plans"
            folder = directory / f"projection-{len(entries)}"
            folder.mkdir()
            operands = folder / "operands.mlir"
            operands.write_text(
                ir.print_generic(operand_program(module, plan["operand_ops"]))
            )
            source = folder / ("tiles.mlir" if rows else "result.mlir")
            source.write_text(plan["tile_program" if rows else "result_program"])
            files = [operands, source]
            roots = plan["source_roots"] if rows else [plan["source_root"]]
            entry = {
                "section": section,
                "index": i,
                "requirements": plan["requirements"],
                "dot_indices": [dot_indices[plan["mapping"], root] for root in roots],
            }
            if rows:
                choices, result = _row_choices(design, directory, source, plan)
                files.extend((choices / "report.json", choices / "source.mlir"))
                if "pack" in plan["alternatives"]:
                    ranges = [
                        [list(pair) for pair in match]
                        for match in result.get("row_ranges", ())
                    ]
                    if result.get("alternatives") != [2, 1] or ranges != [
                        plan["row_ranges"]
                    ]:
                        raise ValueError(
                            "row-packing evidence differs from the selected source ranges"
                        )
                    entry["packing_proof"] = store.add(
                        (choices / "Certificate.lean").read_text()
                    )
                    files.extend(
                        choices / name
                        for name in ("egraph.mlir", "two-tiles.mlir", "row-packed.mlir")
                    )
                elif result["status"] != "no_matching_region":
                    raise ValueError(
                        "unexpected packing evidence for the source-only row plan"
                    )
            entry["files"] = {
                p.relative_to(directory).as_posix(): sha256_file(p) for p in files
            }
            entries.append(entry)
    return entries


def finite_projection(design, mapping, capsule, origin=None):
    """Rediscover the returned SSA projection and check its declared origin before lowering."""
    from merlin.compiler.discovery import discover
    from merlin.compiler.discovery.finite_projection import (
        returned_projection,
        select_plan,
    )

    module = ir.parse((capsule / "program.mlir").read_text())
    report = discover(design, module)
    projection = returned_projection(report, mapping)
    section, plan = projection or (
        "conditional_candidates",
        select_plan(report, "conditional_candidates", mapping),
    )
    kind = {
        "conditional_candidates": "torchao_float",
        "conditional_matrices": "declared_float_matmul",
        "conditional_row_plans": "torchao_float_rows",
        "conditional_row_tiles": "torchao_float_row_tiles",
        "conditional_tile_slices": "torchao_float_tail",
    }[section]
    if origin:
        if origin["kind"] != kind or origin.get("mapping", mapping) != mapping:
            raise ValueError("suite origin differs from the discovered workload")
        if "logical_mnk" in origin:
            shape = plan.get("logical_mnk")
            if section == "conditional_tile_slices":
                shape = json.loads((capsule / "tail.json").read_text())["logical_mnk"]
            if origin["logical_mnk"] != shape:
                raise ValueError("suite geometry differs from the logical workload")
    return module, section, plan
