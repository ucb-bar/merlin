#!/usr/bin/env python3
"""Audit a compiled Atlas application for host regions and staged intermediates.

The generated application ABI places every region boundary in host memory.
An accelerator-to-accelerator edge across two regions therefore still stages
the tensor through that memory. This audit is a compile-time placement gate;
it does not claim that any region has executed or that its numerics are sound.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def audit(artifact: Path) -> dict:
    manifest_raw = (artifact / "manifest.json").read_bytes()
    manifest = json.loads(manifest_raw)
    regions_raw = (artifact / "compiled-regions.json").read_bytes()
    regions = json.loads(regions_raw)
    plan = json.loads((artifact / "selected-plan.json").read_bytes())
    if manifest.get("schema") != "merlin.semantic_application.v1":
        raise ValueError("expected a Merlin semantic application")
    if manifest.get("regions") != regions:
        raise ValueError("compiled region list differs from published manifest")
    if manifest.get("stage_artifacts", {}).get("compiled-regions.json") != hashlib.sha256(regions_raw).hexdigest():
        raise ValueError("compiled region hash differs from published manifest")
    selected = {row["id"]: row for row in plan["selected"]}
    if len(selected) != len(regions) or set(selected) != {row["id"] for row in regions}:
        raise ValueError("selected plan and compiled regions differ")

    producers: dict[str, dict] = {}
    for region in regions:
        if region["placement"] not in {"host", "accelerator"}:
            raise ValueError(f"unknown placement for {region['id']}")
        if selected[region["id"]]["placement"] != region["placement"]:
            raise ValueError(f"placement differs for {region['id']}")
        for value in region["outputs"]:
            if value in producers:
                raise ValueError(f"multiple regions produce {value}")
            producers[value] = region

    edges = []
    for consumer in regions:
        for value in consumer["inputs"]:
            producer = producers.get(value)
            if producer is None or producer["id"] == consumer["id"]:
                continue
            edges.append(
                {
                    "value": value,
                    "producer": producer["id"],
                    "consumer": consumer["id"],
                    "producer_placement": producer["placement"],
                    "consumer_placement": consumer["placement"],
                    "boundary_memory": "host_memory",
                }
            )
    host = [
        {
            "id": region["id"],
            "kind": selected[region["id"]].get("metadata", {}).get("kind"),
            "implementation": selected[region["id"]]["implementation"],
        }
        for region in regions
        if region["placement"] == "host"
    ]
    known_host_precision_conversion = [
        region["id"]
        for region in regions
        if region["placement"] == "accelerator"
        and (
            region["description"].get("precision_conversion") is True
            or region["description"].get("native_export", {}).get("precision_conversion") is True
        )
    ]
    accelerator_edges = [
        row
        for row in edges
        if row["producer_placement"] == "accelerator" and row["consumer_placement"] == "accelerator"
    ]
    # Accelerator wrappers can still prepare or convert values on the host.
    # Absence of the two conditions above is necessary but insufficient for
    # the stronger claim that every numerical operation stays on Atlas.
    return {
        "schema": "merlin.atlas_device_residency_audit.v1",
        "application_manifest_sha256": hashlib.sha256(manifest_raw).hexdigest(),
        "compiled_regions": len(regions),
        "accelerator_regions": len(regions) - len(host),
        "host_regions": host,
        "known_host_precision_conversion_regions": known_host_precision_conversion,
        "inter_region_edges": edges,
        "accelerator_to_accelerator_host_staged_edges": accelerator_edges,
        "no_host_regions_or_staged_intermediates": not host and not edges,
        "no_known_host_numeric_work": not host and not known_host_precision_conversion,
        "host_boundary_preparation_audited": False,
        "all_numerical_work_device_resident_certified": False,
        "scope": "compile_time_placement_only_wrapper_arithmetic_and_execution_not_qualified",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--require-no-known-host-work", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output path must be fresh")
    receipt = audit(args.artifact)
    args.out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "no_host_staging": receipt["no_host_regions_or_staged_intermediates"],
                "host_regions": len(receipt["host_regions"]),
                "staged_edges": len(receipt["inter_region_edges"]),
                "known_host_precision_conversion_regions": len(receipt["known_host_precision_conversion_regions"]),
            }
        )
    )
    if args.require_no_known_host_work and (
        not receipt["no_host_regions_or_staged_intermediates"] or not receipt["no_known_host_numeric_work"]
    ):
        raise SystemExit("application has host work or host-staged intermediate tensors")


if __name__ == "__main__":
    main()
