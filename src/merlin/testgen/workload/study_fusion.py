"""Publish and replay dispatch choices for source-derived study bundles."""

from os.path import relpath
from pathlib import Path

from merlin.common.digest import canonical_sha256, sha256_file, write_pretty_json
from merlin.oot.repository.dispatch_catalog import choices, discovery_digest, publish, read_catalog, replay, tune
from merlin.oot.repository.hooks import PLAN


def emit_fusion(design, report, repository, destination, *, bundles=(), elements=frozenset(),
                limit=64, replay_budget=0, runner=None, verify_cpu=True):
    """Publish guarded choices for the exact input, then optionally execute paired rounds."""
    if replay_budget < 0 or limit < 1:
        raise ValueError("dispatch enumeration needs a positive limit and a nonnegative replay budget")
    if not verify_cpu and (replay_budget or runner is not None):
        raise ValueError("discovery-only publication cannot replay or time candidates")
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=False)
    captured = [(app["bundle"], app["bundle_sha256"]) for app in report["captures"]]
    captured.extend((path, sha256_file(Path(path) / "bundle.json")) for path in bundles)
    receipts = {}
    plan = Path(repository) / PLAN
    configuration = canonical_sha256([design.sha256, discovery_digest(), sorted(elements), limit, verify_cpu,
                                      sha256_file(plan) if plan.is_file() else None])[:8]
    output = {"schema": "merlin.study.fusion.v1", "study_panel_sha256": canonical_sha256(report),
              "replay_budget_per_program": replay_budget, "catalogs": receipts, "finished": False}
    for path, digest in dict.fromkeys(captured):
        if sha256_file(Path(path) / "bundle.json") != digest:
            raise ValueError(f"{path}: source bundle differs from the study")
        name = f"study-{digest[:20]}-{configuration}"
        if name in receipts:
            continue
        receipt = {"bundle_sha256": digest, "programs": {}}
        receipts[name] = receipt
        try:
            existing = Path(repository) / "experiment/dispatch" / name / "catalog.json"
            if existing.is_file():
                catalog, _, index = read_catalog(repository, name, design, bundle=path)
                if sorted(elements) != index["elements"]:
                    raise ValueError("existing study catalog uses different authored element types")
            else:
                catalog, index = publish(path, design, repository, catalog=name, limit=limit,
                                         elements=elements, verify_cpu=verify_cpu)
        except (OSError, RuntimeError, ValueError) as error:
            receipt.update(status="publication_refused", reason=str(error))
            write_pretty_json(destination / "fusion.json", output)
            continue
        receipt.update(status="published", catalog=relpath(catalog / "catalog.json", destination),
                       bundle=relpath(path, destination), validation=index["validation"])
        measurable = False
        for program in index["programs"]:
            options, search = choices(catalog, index, program)
            measurable |= bool(options)
            published = index["programs"][program]
            row = {"choices": options, "verified": [],
                   "complete": published["components_complete_for_candidates"],
                   "refusals": search.get("refusals", []),
                   **{field: published[field] for field in ("source_sites", "device_sites", "host_sites",
                      "candidate_regions", "conditional_candidates", "bound_tiles",
                      "components", "listed_component_covers", "capped_components", "multi_op_regions",
                      "multi_site_regions", "sites_with_device_alternatives",
                      "rule_partitions_complete", "components_complete_for_candidates")}}
            receipt["programs"][program] = row
            for option in options[:replay_budget]:
                folder = destination / name / program / option["choice"]
                entry = {"choice": option["choice"]}
                try:
                    result = replay(repository, name, design, program, option["choice"], folder, bundle=path)
                    entry.update(status="cpu_iface_checked", check=result["check"],
                                 path=folder.relative_to(destination).as_posix())
                except (OSError, RuntimeError, ValueError) as error:
                    entry.update(status="refused", reason=str(error))
                row["verified"].append(entry)
        if runner is not None and measurable:
            try:
                tune(repository, name, design, destination / name / "timed", runner, bundle=path)
                receipt["timing"] = f"{name}/timed/catalog-tuning.json"
            except (OSError, RuntimeError, ValueError) as error:
                receipt["timing_refused"] = str(error)
        elif runner is not None:
            receipt["timing_status"] = "no_dispatch_alternatives"
        write_pretty_json(destination / "fusion.json", output)
    output["finished"] = True
    write_pretty_json(destination / "fusion.json", output)
    return output
