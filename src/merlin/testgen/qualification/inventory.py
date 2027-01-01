"""List the files of each bundled design and what backs every instruction form it declares."""

import argparse
import json
from collections import Counter
from pathlib import Path

from merlin.common.digest import canonical_sha256, sha256_file
from merlin.contracts import load_design
from merlin.contracts.authored import load_systems
from merlin.contracts.model import Design
from merlin.contracts.structure import check_structure, system_only
from merlin.contracts.views import Record


def check_guards(design: Design) -> Record:
    """One decoder witness per declared case. Missing predicates are not successful tests."""
    from merlin.testgen.qualification.guards import generate

    cases = list(generate(design.isa))
    return {"scope": "declared_case_predicates", "device_executed": False,
            "positive": sum(c["kind"] == "cases" for c in cases),
            "negative": sum(c["kind"] == "forbidden" for c in cases),
            "matched": sum(c["status"] == "matched" for c in cases),
            "blocked": [c for c in cases if c["status"] == "blocked"],
            "witnesses_sha256": canonical_sha256(cases) if cases else None}


def inspect_package(root: Path, *, qualify: bool = False) -> Record:
    check_structure(root)
    result: Record = {
        "files": {file.name: sha256_file(file) for file in sorted(root.glob("*.py"))},
    }
    if not system_only(root):
        from merlin.testgen.qualification.operations import catalog

        design = load_design(root)
        table = catalog(design)
        forms = table["forms"]
        modes = {op["id"]: op for op in design.isa["instructions"]}
        packets = design.software.get("programming", {}).get("packet_pipeline", {})
        routes = {route["instruction"] for route in packets.get("routes", [])}
        result["component"] = {
            "design_sha256": design.sha256,
            "instructions": len(modes),
            "mappings": {name: {"family": row["family"], "semantics_sha256": row["semantics_sha256"]}
                         for name, row in table["mappings"].items()},
            "execution_families": design.software.get("dataflow", {}).get("families", {}),
            "programming": sorted(design.software.get("programming", {})),
            "forms": {
                key: {
                    "availability": row["availability"],
                    "compiler_use": row["compiler_use"],
                    "mappings": row["mappings"],
                    "register_operands": bool(modes[key.partition(".")[0]].get("register_operands")),
                    "packet_route": key.partition(".")[0] in routes,
                    "evidence": [field for field in (
                        "equations", "numerical_candidates", "scalar", "issue_effect", "transition",
                        "reduction_modes", "lane_operation", "mask_control", "warp_operation", "load_port", "partial_update",
                        "vector_operation", "vector_transfer", "lane_transfer", "lane_exchange", "local_barrier", "lane_fence",
                    ) if row.get(field)],
                }
                for key, row in forms.items()
            },
            "unresolved": {name: view["unresolved"] for name, view in design.record().items()
                           if isinstance(view, dict) and view.get("unresolved")},
        }
        records = result["component"]["forms"]
        result["component"]["evidence_counts"] = dict(sorted(Counter(
            fact for row in records.values() for fact in row["evidence"]
        ).items()))
        if qualify:
            result["component"]["guards"] = check_guards(design)
    if (root / "sys.py").exists():
        definitions: list[Design] = []
        systems, sources = load_systems(root, components=definitions)
        parents = {parent for system in systems for parent in system.lineage}
        result["inherited_files"] = {k: v for k, v in sources.items() if "/" in k and k.split("/")[0] in parents}
        result["component_inputs"] = {k: v for k, v in sources.items() if "/" in k and k not in result["inherited_files"]}
        profiles = {}
        for system in systems:
            record = system.record()
            locations = {**record["cores"], "shared": record.get("shared", {})}
            profiles[system.name] = {
                "lineage": list(system.lineage),
                "interfaces": {
                    f"{location}/{role}": {
                        "implementation_sha256": unit["implementation_sha256"],
                        "unresolved": unit["unresolved"],
                    }
                    for location, units in locations.items() for role, unit in units.items()
                },
            }
            if qualify:
                from merlin.testgen.qualification.systems import qualify_system

                profiles[system.name]["qualification"] = qualify_system(system, definitions)
        result["systems"] = profiles
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("designs", type=Path, help="directory holding one folder per design, each with a spec/")
    parser.add_argument("--qualify", action="store_true", help="include case predicates and component CPU witnesses")
    args = parser.parse_args()
    print(json.dumps({p.parent.name: inspect_package(p, qualify=args.qualify) for p in sorted(args.designs.glob("*/spec"))}, indent=2))
