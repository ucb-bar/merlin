"""Link host/device projections to their source dot witnesses and guarded row equations."""

from pathlib import Path

from merlin.common.digest import sha256_file
from merlin.compiler.discovery.finite_projection import operand_program
from merlin.compiler.frontend import ir
from merlin.testgen.eqsat import generate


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
                from merlin.testgen.quantization.row_pair import read_row_case

                recorded = directory / "choices"
                if (directory / "rows.json").is_file() and (
                    recorded / "report.json"
                ).is_file():
                    import json

                    case = read_row_case(directory)
                    if (
                        case["mapping"] != plan["mapping"]
                        or (directory / "tiles.mlir").read_text() != source.read_text()
                    ):
                        raise ValueError(
                            "frozen row capsule differs from its discovered source projection"
                        )
                    choices = recorded
                    result = json.loads((choices / "report.json").read_text())
                else:
                    choices = folder / "choices"
                    result = generate(
                        design,
                        choices,
                        mapping=plan["mapping"],
                        program=source,
                        rule="tile-rows",
                    )
                files.extend((choices / "report.json", choices / "source.mlir"))
                if "pack" in plan["alternatives"]:
                    if result.get("alternatives") != [2, 1] or result.get(
                        "row_ranges"
                    ) != [plan["row_ranges"]]:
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
