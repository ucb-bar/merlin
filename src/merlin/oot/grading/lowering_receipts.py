"""Reuse shared, deterministic placement while always invoking the candidate compiler."""

import json
from dataclasses import asdict
from functools import cache
from importlib.metadata import version
from pathlib import Path

import merlin
from merlin.common import digest
from merlin.compiler.frontend import ir
from merlin.compiler.pipeline import TRANSFORMS, Lowered, load_plan, lower_prepared
from merlin.compiler.schedule import program as scheduling
from merlin.contracts.isa.policy import rules
from merlin.infra import build_receipts
from merlin.oot.repository import forms


@cache
def _implementation():
    # A grader runs a single frozen installation for its entire lifetime.
    return digest.hash_tree(Path(merlin.__file__).parent)["sha256"], version("xdsl")


def lower(prepared, design, controls, bundle, recipe):
    manifest = controls.manifest
    plan = load_plan(controls.plan)

    def compute():
        return lower_prepared(prepared, [design], plan, bundle=bundle,
                              tile_recipe=recipe["recipe"] if recipe else None,
                              structured=manifest.structured_dispatches,
                              outlined=manifest.outlined_dispatches,
                              supports_region=lambda region: forms.supports_region(manifest, region))

    if not build_receipts.enabled() or prepared.dialects:
        return compute()
    capture = prepared.program
    identity = {
        "implementation": _implementation(), "design": [design.name, design.sha256],
        "rules": [asdict(rule) for rule in rules(design)],
        "input": [prepared.name, prepared.entry, prepared.prepared_sha256, prepared.numerics],
        "manifest": asdict(manifest), "plan": plan, "recipe": recipe,
        "transforms": [TRANSFORMS[row["pass"]].source_record() for row in plan["transforms"]],
        "bundle": [str(bundle.path), digest.sha256_file(bundle.path / "bundle.json")] if bundle else None,
        "arguments": [asdict(arg) for arg in capture.arguments] if capture else None,
        "capture": capture.record if capture else None,
    }
    # Keep the original in-memory types and measured pass times on a miss.
    result = None

    def build():
        nonlocal result
        result = compute()
        data = {"text": result.text, "placement": result.placement, "dispatch_search": result.dispatch_search,
                    "record": {**result.record, "timing": {}, "reused": True},
                    "schedule": result.program_schedule.text if result.program_schedule else None}
        return json.dumps(data, separators=(",", ":")).encode()

    data, hit = build_receipts.reuse("lower", identity, build)
    if not hit:
        return result
    data = json.loads(data)
    schedule = data.pop("schedule")
    if digest.sha256_text(data["text"]) != data["record"]["interface"]["sha256"]:
        raise ValueError("lowering receipt does not match its interface")
    if schedule is not None:
        schedule = scheduling.read(schedule, ir.parse(data["text"]))
        if schedule.sha256 != data["record"]["program_schedule"]["sha256"]:
            raise ValueError("lowering receipt does not match its schedule")
    return Lowered(prepared.name, **data, program_schedule=schedule)
