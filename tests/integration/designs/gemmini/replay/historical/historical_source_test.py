"""Template: historical_source.py copies this file beside the index.json it writes.

There it checks the exported programs and their comparisons against that index.
"""

from functools import cache
import gzip
import hashlib
import json
from pathlib import Path

import pytest

from merlin.common.digest import sha256_file


file_digest = cache(sha256_file)


ROOT = Path(__file__).resolve().parent
if not (ROOT / "index.json").is_file():
    pytest.skip("template: runs as test_source_replay.py in the output directory of historical_source.py, beside the index.json it writes", allow_module_level=True)
INDEX = json.loads((ROOT / "index.json").read_text())


@cache
def raw_graph_digest(path):
    with gzip.open(path, "rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def test_source_coverage():
    assert len(INDEX["cases"]) == 6
    assert INDEX["model2mlir_programs"] == 12
    parent = ROOT.parent / "index.json"
    assert INDEX["historical_index_sha256"] == file_digest(parent)
    archived = json.loads(parent.read_text())
    provenance = json.loads((ROOT / "provenance.json").read_text())
    assert provenance["rows_sha256"] == archived["rows_sha256"]
    assert provenance["prior_model2mlir"] == 153
    assert provenance["counts"] == {
        "retained_pytorch_loader": 26, "pytorch_from_capsule_operation": 105,
        "retained_loader_and_quantized_fx": 6, "pytorch_from_capsule_and_recorded_abi": 22,
    }
    screens = {row["case"]: row["receipt_sha256"] for row in archived["cases"] if row["status"] == "source_screen_only"}
    assert {case["case"]: case["receipt_sha256"] for case in INDEX["cases"]} == screens


@pytest.mark.parametrize("case", INDEX["cases"], ids=lambda case: case["case"])
@pytest.mark.parametrize("kind", ["original_loader", "frozen_quantized_fx"])
def test_source_evidence(case, kind):
    folder = ROOT / case["case"] / kind
    result = case[kind]
    assert json.loads((folder.parent / "result.json").read_text()) == case
    assert file_digest(folder / "forward.mlir") == result["mlir_sha256"]
    assert file_digest(folder / "program.mlir") == result["prepared_sha256"]
    assert file_digest(folder / "candidates.json") == result["candidates_sha256"]
    assert file_digest(folder / "proof-index.json") == result["proof_index_sha256"]
    for link in json.loads((folder / "proof-index.json").read_text()):
        assert file_digest(folder / link["graph"]) == link["graph_sha256"]
        if link.get("encoding") == "gzip":
            assert raw_graph_digest(folder / link["graph"]) == link["graph_text_sha256"]
        record = INDEX["proofs"][link["proof"]]
        assert file_digest(ROOT / record["file"]) == link["proof"]
        if record["status"] == "kernel_checked":
            assert link["definition"] in record["checked_definitions"]
    assert not result["opaque"]
    assert all(row["byte_exact"] for row in result["eager_vs_export"])
    if kind == "frozen_quantized_fx":
        assert all(row["byte_exact"] for row in result["eager_vs_archived_quantized"])
    else:
        assert result["eager_vs_archived_quantized"] is None
    if result["status"] in ("verified", "numerical_mismatch"):
        assert all(row["byte_exact"] for row in result["received_vs_prepared"])
        for row in result["mlir_vs_eager"]:
            if kind == "original_loader":
                assert row["within_policy"] == (row["max_abs"] == 0.)
        assert all(row["within_policy"] for row in result["mlir_vs_eager"]) == (result["status"] == "verified")
    else:
        pytest.fail(f"missing full independent execution for {case['case']}/{kind}: {result['status']}")
