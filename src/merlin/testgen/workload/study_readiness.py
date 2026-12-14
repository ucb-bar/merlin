"""Join published application, dialect, and test evidence for a study review."""

import json
from os.path import relpath
from pathlib import Path

from merlin.common.digest import canonical_sha256, sha256_file, write_pretty_json
from merlin.contracts.dialects.machine import isa_digest, operations
from merlin.contracts.dialects.virtual import virtual_tile_signatures
from merlin.oot.repository.dispatch_catalog import choices, read_catalog
from merlin.oot.repository.manifest import MANIFEST


def _read(path):
    return json.loads(path.read_text())


def _application(design, repository, capture, catalogs):
    bundle = Path(capture["bundle"])
    if sha256_file(bundle / "bundle.json") != capture["bundle_sha256"]:
        raise ValueError(f"{bundle}: application capture changed after planning")
    phases = capture["phases"]
    result = {"capture_format": capture["format"], "bundle_sha256": capture["bundle_sha256"],
              "live_sections": len(capture["live_sections"]),
              "declared_outputs": len(capture.get("phase_outputs", ())), "quality": capture.get("quality"),
              "programs": {}}
    name = catalogs.get(capture["bundle_sha256"])
    if name is None:
        result["status"] = "catalog_missing"
        return result
    directory, _, catalog = read_catalog(repository, name, design, bundle=bundle)
    path = directory / "catalog.json"
    result["catalog"] = relpath(path)
    result["catalog_sha256"] = sha256_file(path)
    result["validation"] = catalog.get("validation", {"interface_verified": True, "cpu_checked": True})
    for phase in phases:
        name = phase["program"]
        row = catalog["programs"][name]
        _, search = choices(directory, catalog, name)
        coverage = {site for alternative in search["alternatives"] if alternative["unit"] != "host"
                    for site in alternative["sites"]}
        result["programs"][name] = {**row, "phase": phase["phase"], "sites_with_device_alternatives": len(coverage),
                                     "distinct_source_aten_overloads": len(phase["aten_overloads"])}
    rows = result["programs"].values()
    compute = [row for row in rows if row["source_sites"]]
    uncovered = [row["phase"] for row in compute if not row["candidate_regions"] and not row["bound_tiles"]]
    result["phases_without_device_candidates"] = uncovered
    if uncovered:
        result["status"] = "no_device_candidates" if len(uncovered) == len(compute) else "incomplete_device_coverage"
    elif any(not row["rule_partitions_complete"] or not row["components_complete_for_candidates"] for row in rows):
        result["status"] = "enumeration_capped"
    elif not result["validation"]["cpu_checked"]:
        result["status"] = "baseline_requires_cpu_check"
    else:
        result["status"] = "declared_rules_enumerated"
    result["host_contraction_sites"] = sum(row["host_sites"] for row in compute)
    result["device_fusion_regions"] = sum(row["connected_regions"] for row in compute)
    return result


def audit(design, panel, repository, *, dialect, functional=None, performance=None, profile_inventory=None):
    """Check scope and provenance before presenting prepared evidence as study inputs."""
    if panel["design_sha256"] != design.sha256:
        raise ValueError("study panel describes a different design")
    machine = _read(dialect / "dialect/isa/machine.json")
    if (machine["design_sha256"], machine["isa_sha256"]) != (design.sha256, isa_digest(design)):
        raise ValueError("generated machine dialect describes a different design")
    declared = operations(design)
    verified = _read(dialect / "verification.json")
    if not verified["native"] or declared != machine["operations"] or verified["operations"] != len(declared):
        raise ValueError("the generated ISA surface lacks a complete native check")
    tiles = virtual_tile_signatures(design)
    if verified["tile_witnesses"] != len(tiles):
        raise ValueError("the selected generated tile surface lacks matching semantic witnesses")
    semantic_gaps = design.numerics.get("unresolved", ())
    catalogs = {}
    compiler_manifest = sha256_file(repository / MANIFEST)
    for path in sorted((repository / "experiment/dispatch").glob("*/catalog.json")):
        record = _read(path)
        if record["design_sha256"] == design.sha256 and record["compiler_manifest_sha256"] == compiler_manifest:
            digest = record["bundle_sha256"]
            if digest in catalogs:
                raise ValueError(f"ambiguous dispatch catalog for bundle {digest}")
            catalogs[digest] = path.parent.name
    applications = {capture["application"]: _application(design, repository, capture, catalogs)
                    for capture in panel["captures"]}
    blockers = [f"{name}: {row['status']}" for name, row in applications.items()
                if row["status"] != "declared_rules_enumerated"]
    blockers.extend(f"{name}: numerical qualification unresolved" for name, row in applications.items()
                    if "unresolved" in (row["quality"] or {}))
    blockers.extend(f"{name}: capture missing" for name in panel["unprovided_applications"])
    blockers.extend(f"numerical declaration: {gap}" for gap in semantic_gaps)
    if uncovered := sorted(design.software["mappings"].keys() - tiles.keys()):
        blockers.extend(f"{name}: no generated executable tile semantics" for name in uncovered)
    for name, reason in panel.get("unrealized_performance_mappings", {}).items():
        blockers.append(f"{name}: {reason['reason']}")
    result = {"schema": "merlin.study_readiness.v1", "target": design.name, "design_sha256": design.sha256,
              "panel_sha256": canonical_sha256(panel),
              "dialect": {**verified, "tile_mappings": sorted(tiles), "declared_semantic_gaps": semantic_gaps},
              "applications": applications, "blockers": blockers}
    if functional is None:
        blockers.append("no functional gate supplied")
    else:
        if functional["design_sha256"] != design.sha256 or functional["facts_sha256"] != panel["facts_sha256"]:
            raise ValueError("functional gate differs from the design or RTL facts")
        selected = [functional["full_cases"][name] for name in functional["selected"]]
        result["functional"] = {"cases": len(selected), "device_interface_cases": sum(
            row["placement"] != "host" for row in selected), "uncovered": functional["uncovered"],
            "cpu_replay_passed": functional.get("replay", {}).get("ok") is True}
        if functional["uncovered"] or not any(row["placement"] != "host" for row in selected):
            blockers.append("functional gate has uncovered obligations or no device interface witnesses")
        if not result["functional"]["cpu_replay_passed"]:
            blockers.append("functional gate lacks a passing CPU replay")
    if performance is None:
        blockers.append("no measured performance gate supplied")
    else:
        if performance["panel_sha256"] != result["panel_sha256"]:
            raise ValueError("performance gate differs from the study panel")
        result["performance"] = {key: performance[key] for key in ("engine", "scope", "selected_cases", "uncovered")}
        if performance["uncovered"] or not performance["selected_cases"]:
            blockers.append("measured performance gate has missing cases")
    if profile_inventory is not None:
        result["profile_inventory"] = profile_inventory
        blockers.extend(f"{wrapper}: per-wrapper qualification pending" for wrapper in profile_inventory["unqualified"])
    return result | {"evidence_checks_passed": not blockers}


def configure(parser):
    parser.add_argument("spec", type=Path)
    for name in ("panel", "oot", "dialect", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--functional", type=Path)
    parser.add_argument("--performance", type=Path)
    parser.add_argument("--profile-matrix", type=Path, help="include the coverage of a target's RTL configuration inventory")


def run(args):
    from merlin.contracts import load_design

    profile_inventory = None
    if args.profile_matrix:
        inventory = _read(args.profile_matrix)
        # The profile matrix is an obligation roster. A single selected
        # design receipt cannot certify another wrapper's ISA or semantics.
        profile_inventory = {"unqualified": sorted(inventory["rtl_wrappers"]),
                             "source_sha256": sha256_file(args.profile_matrix)}
    record = audit(load_design(args.spec), _read(args.panel), args.oot, dialect=args.dialect,
                   functional=_read(args.functional) if args.functional else None,
                   performance=_read(args.performance) if args.performance else None,
                   profile_inventory=profile_inventory)
    write_pretty_json(args.out, record, mkdir=True)
    for blocker in record["blockers"]:
        print(blocker)
    return 0 if record["evidence_checks_passed"] else 1
