"""Content-bound CCA observations for review of compiler-author citations."""

import json
from pathlib import Path

from merlin.common.digest import canonical_sha256, sha256_bytes
from merlin.common.disk import open_text

SCHEMA = "merlin.cca_citations.v1"


def _observations(report):
    return (*report.get("compiler_hints", ()), *report.get("extra_operand_reads", ()))


def issue(report, report_sha256):
    """Identify the exact offer shown to the author, including its input and path scope."""
    citations = {}
    for hint in _observations(report):
        record = {
            "schema": SCHEMA,
            "analysis_sha256": report_sha256,
            "inputs": report["inputs"],
            "family": hint["family"],
            "hint_sha256": canonical_sha256(hint),
        }
        citations[canonical_sha256(record)] = record
    return {"schema": SCHEMA, "citations": citations}


def verify(analysis, broker_log, citation):
    """Resolve one citation in a successful evaluator-owned broker call and the matching report."""
    data = Path(analysis).read_bytes()
    report = json.loads(data)
    if report.get("schema") != "merlin.cca_analysis":
        raise ValueError("expected a CCA analysis report")
    issued = issue(report, sha256_bytes(data))
    expected = issued["citations"].get(citation)
    if expected is None:
        raise ValueError("citation does not match this CCA report")
    with open_text(broker_log) as log:
        for line in log:
            call = json.loads(line)
            evidence = call.get("evidence") or {}
            if (call.get("action") == "cca_analyze" and call.get("error") is False
                    and evidence.get("schema") == SCHEMA
                    and evidence.get("citations", {}).get(citation) == expected):
                hint = next(h for h in _observations(report) if canonical_sha256(h) == expected["hint_sha256"])
                return {
                    **expected, "citation": citation, "observation": hint,
                    "expert_catalog_bound": "expert_catalog" in call.get("bound", ()),
                }
    raise ValueError("citation is absent from the successful CCA broker calls")
