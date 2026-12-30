"""Report which PyTorch operator sites of captured models fall in a region the compiler can send to the accelerator."""

import hashlib
import json
from collections import Counter

from merlin.api import prepare
from merlin.compiler.discovery import discover


def read_witnesses(design, expected, executions):
    witnesses = [json.loads(path.read_text()) for path in executions]
    for w in witnesses:
        if (
            w.get("schema") != "merlin.device_witness"
            or w.get("design_sha256") != design.sha256
            or w.get("comparison") != "exact"
            or w.get("bundle_sha256") not in expected
            or w.get("outputs_checked", 0) < 1
            or not w.get("instructions")
        ):
            raise ValueError("invalid or unrelated evaluator execution receipt")
    return witnesses


def matching_witnesses(witnesses, digest, program, region):
    return [
        j
        for j, w in enumerate(witnesses)
        if w["bundle_sha256"] == digest
        and w["program"] == program.name
        and w["prepared_sha256"] == program.prepared_sha256
        and w["region"] == region
    ]


def coverage(design, inventory, bundles, executions=()):
    catalog = json.loads(inventory.read_text())
    if catalog.get("schema") != "m2m.aten_coverage":
        raise ValueError("requires a model2MLIR ATen inventory")
    expected = {row["bundle_sha256"] for row in catalog["captures"]}
    sites = {
        (s["bundle_sha256"], s["program"], s["site"]): dict(
            s, status="observed", regions=[]
        )
        for s in catalog["sites"]
    }
    witnesses = read_witnesses(design, expected, executions)
    consumed = set()
    seen, programs = set(), []
    deployed_sites = []
    reverse = {name: [] for name in design.software["mappings"]}
    for path in bundles:
        raw = (path / "bundle.json").read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest in seen or digest not in expected:
            raise ValueError(
                "bundle is duplicated or absent from the registry inventory"
            )
        seen.add(digest)
        for program in prepare(path):
            result = discover(design, program.prepared_text)
            # A quantizer can replace call sites and reuse FX node names. Only
            # assign an original-site match when the source graphs are identical.
            quantized = bool(program.program.record.get("quantization"))
            deployed = {
                row["site"]: dict(
                    row, bundle_sha256=digest, program=program.name, regions=[]
                )
                for row in program.program.record.get("deployed_aten_sites", [])
            }
            deployed_sites.extend(deployed.values())
            for index, region in enumerate(result["regions"]):
                witness = {"bundle_sha256": digest, "program": program.name, "region": index}
                receipts = matching_witnesses(witnesses, digest, program, region)
                consumed.update(receipts)
                witness["execution_receipts"] = receipts
                reverse[region["mapping"]].append(witness)
                for site in region["original_sites"]:
                    rows = [deployed.get(site)]
                    if not quantized:
                        rows.append(sites.get((digest, program.name, site)))
                    for row in rows:
                        if row:
                            row["regions"].append(index)
                            row["status"] = "contains_matched_region"
                            if receipts:
                                row.setdefault("executed_regions", []).append(index)
            programs.append(
                {
                    "bundle_sha256": digest,
                    "program": program.name,
                    "quantized_graph": quantized,
                    "candidates": result,
                }
            )
    if len(consumed) != len(witnesses):
        raise ValueError(
            "execution evidence differs from the prepared program or region"
        )
    if seen != expected:
        raise ValueError("missing a bundle in the registry inventory")
    matched = Counter(r["overload"] for r in sites.values() if r["regions"])
    executed = Counter(
        r["overload"] for r in sites.values() if r.get("executed_regions")
    )
    deployed_matched = Counter(s["overload"] for s in deployed_sites if s["regions"])
    stages = {
        m: {s["instruction"] for s in row["stages"]}
        for m, row in design.software["mappings"].items()
    }
    instructions = {
        inst["id"]: {
            "mappings": [m for m, ids in stages.items() if inst["id"] in ids],
            "object_audits": [
                i for i, w in enumerate(witnesses) if inst["id"] in w["instructions"]
            ],
        }
        for inst in design.isa["instructions"]
    }
    return {
        "schema": "merlin.aten_coverage",
        "design_sha256": design.sha256,
        "torch": catalog["torch"],
        "registry_count": catalog["registry_count"],
        "observed_overloads": catalog["observed_overloads"],
        "registry": {
            op: {
                **row,
                "sites_with_matched_regions": matched[op],
                "deployed_sites_with_matched_regions": deployed_matched[op],
                "sites_with_executed_regions": executed[op],
            }
            for op, row in catalog["registry"].items()
        },
        "sites": list(sites.values()),
        "deployed_sites": deployed_sites,
        "programs": programs,
        "mapping_witnesses": reverse,
        "machine_modes": instructions,
        "execution_receipts": witnesses,
    }
