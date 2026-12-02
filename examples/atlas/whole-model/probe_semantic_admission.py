#!/usr/bin/env python3
"""Check whether diagnostic full-model Linalg fits Merlin's semantic source subset."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from merlin.semantic_compiler.linalg_bridge import translate_linalg_text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--linalg", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("fresh report path required")
    raw = args.linalg.read_bytes()
    report = {
        "schema": "merlin.atlas_semantic_source_probe.v1",
        "linalg_sha256": hashlib.sha256(raw).hexdigest(),
        "target_identity": "atlas-diagnostic-source-only",
        "application_status": "not_compiled",
    }
    try:
        translated = translate_linalg_text(
            raw.decode(),
            entry="forward",
            target_identity=report["target_identity"],
            lowering_policy="diagnostic",
        )
    except (ValueError, TypeError, RuntimeError, NotImplementedError) as error:
        report.update(
            status="semantic_source_refused",
            error_type=type(error).__name__,
            reason=str(error),
        )
    else:
        report.update(
            status="semantic_source_admitted",
            request_digest=translated.request.digest(),
            source_operation_count=len(translated.source_operations),
            semantic_node_count=len(translated.request.nodes),
        )
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": report["status"], "reason": report.get("reason")}))


if __name__ == "__main__":
    main()
