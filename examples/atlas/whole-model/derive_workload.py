#!/usr/bin/env python3
"""Derive the complete SmolVLA action-chunk schedule from a captured session."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml
from aggregate_measurements import WORKLOAD_SCHEMA, validate_workload

STAGES = ("prefix_encode", "flow_denoise", "action_decode")


def derive(
    contract: dict[str, Any],
    *,
    contract_sha256: str,
    quantization_id: str,
    phase_map: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    if contract.get("version") != 2 or contract.get("kind") != "action_chunk":
        raise ValueError("expected a version-2 action_chunk session")
    if tuple(contract.get("stages", ())) != STAGES:
        raise ValueError("SmolVLA source stage list differs")
    schedule = contract.get("stage_schedule")
    if not isinstance(schedule, list) or tuple(row.get("name") for row in schedule) != STAGES:
        raise ValueError("SmolVLA source schedule differs")
    if any(row.get("timed") is not True for row in schedule):
        raise ValueError("all three source stages must be timed")
    if [row.get("execution") for row in schedule] != ["compiled", "compiled_recurrent", "compiled"]:
        raise ValueError("all three source stages must be compiled")
    counts = [row.get("steps") for row in schedule]
    if any(type(count) is not int or count <= 0 for count in counts) or counts[0] != 1 or counts[2] != 1:
        raise ValueError("invalid source stage invocation counts")
    parameters = contract.get("parameters", {})
    if (
        parameters.get("denoise_steps") != counts[1]
        or parameters.get("prefix_policy") != "compiled_in_continuous_session"
    ):
        raise ValueError("source recurrence or prefix policy differs")
    if parameters.get("action_horizon") != 50 or parameters.get("batch") != 1:
        raise ValueError("expected the pinned 50-action, batch-one capture")
    provenance = contract.get("provenance", {})
    if (
        provenance.get("checkpoint") != "lerobot/smolvla_base"
        or not provenance.get("checkpoint_revision")
        or provenance.get("full_checkpoint") is not True
    ):
        raise ValueError("checkpoint provenance differs")
    if phase_map is None:
        phase_map = {name: ["complete"] for name in STAGES}
    if set(phase_map) != set(STAGES):
        raise ValueError("phase map must name every source stage exactly once")
    workload = {
        "schema": WORKLOAD_SCHEMA,
        "model_revision": f"{provenance['checkpoint']}@{provenance['checkpoint_revision']}",
        "quantization_id": quantization_id,
        "workload_scope": "action_chunk",
        "source_contract_sha256": contract_sha256,
        "source_paper_ready": contract.get("paper_ready") is True,
        "source_input_kind": provenance.get("input_source", "unknown"),
        "stages": [
            {"id": name, "invocations": count, "phases": phase_map[name]}
            for name, count in zip(STAGES, counts, strict=True)
        ],
    }
    return validate_workload(workload)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session-contract", type=Path, required=True)
    parser.add_argument("--quantization-id", required=True)
    parser.add_argument("--phase-map", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    raw = args.session_contract.read_bytes()
    contract = yaml.safe_load(raw)
    if not isinstance(contract, dict):
        raise ValueError("session contract must be an object")
    phase_map = json.loads(args.phase_map.read_text()) if args.phase_map else None
    workload = derive(
        contract,
        contract_sha256=_sha256(raw),
        quantization_id=args.quantization_id,
        phase_map=phase_map,
    )
    args.out.write_text(json.dumps(workload, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
