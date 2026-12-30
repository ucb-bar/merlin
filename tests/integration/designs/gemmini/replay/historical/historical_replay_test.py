"""Template: historical_capsules.py copies this file beside the index.json it writes.

There it checks the index against the archive, which is not distributed with the repository.
MERLIN_HISTORICAL_REPLAY names the archive directory when it has moved.
"""

import json
import os
import shutil
from pathlib import Path

import pytest

from merlin.common.digest import sha256_file

ROOT = Path(__file__).resolve().parent
if not (ROOT / "index.json").is_file():
    pytest.skip("template: runs as test_historical.py in the output directory of historical_capsules.py, beside the index.json it writes", allow_module_level=True)
INDEX = json.loads((ROOT / "index.json").read_text())
ARCHIVE = Path(os.environ.get("MERLIN_HISTORICAL_REPLAY", INDEX["archive_hint"]))


@pytest.mark.parametrize("case", INDEX["cases"], ids=lambda c: c["case"])
def test_historical_obligation(case):
    assert sha256_file(ARCHIVE / case["receipt"]) == case["receipt_sha256"]
    if case["status"] == "source_screen_only":
        assert not (ARCHIVE / case["case"] / "forward.mlir").exists()
        return
    source = ARCHIVE / case["mlir"]
    assert sha256_file(source) == case["mlir_sha256"]
    if case["status"] == "matched_region":
        folder = (ROOT / case["proof_index"]).parent
        links = json.loads((ROOT / case["proof_index"]).read_text())
        report = json.loads((folder / "candidates.json").read_text())
        expected = {(section, i) for section in ("regions", "partitions", "grouped_products", "rewrite_candidates")
                    for i in range(len(report.get(section, ())))}
        assert expected == {(link["section"], link["index"]) for link in links}
        for link in links:
            proof = INDEX["proofs"][link["proof"]]
            certificate = ROOT / proof["file"]
            assert sha256_file(certificate) == link["proof"]
            assert f"#print axioms {link['definition']}" in certificate.read_text().splitlines()
            if proof["status"] == "kernel_checked":
                assert link["definition"] in proof["checked_definitions"]
            assert sha256_file(folder / link["graph"]) == link["graph_sha256"]
    if spec := os.environ.get("MERLIN_DESIGN_SPEC"):
        from merlin.compiler.discovery import discover
        from merlin.contracts import load_design

        design = load_design(spec)
        assert INDEX["design_sha256"] == design.sha256
        actual = discover(design, source.read_text())
        if case["status"] == "matched_region":
            assert actual == json.loads((folder / "candidates.json").read_text())
        else:
            assert not actual["regions"] and not actual.get("rewrite_candidates") and not actual.get("grouped_products")


@pytest.mark.parametrize("digest", sorted(INDEX["proofs"]))
def test_historical_certificate(digest, tmp_path):
    record = INDEX["proofs"][digest]
    certificate = ROOT / record["file"]
    assert digest == record["certificate_sha256"] == sha256_file(certificate)
    if project := os.environ.get("MERLIN_LEAN_PROJECT"):
        from merlin.compiler.discovery.certificate import check_certificate

        path = tmp_path / certificate.name
        shutil.copyfile(certificate, path)
        checked = check_certificate(path, Path(project), os.environ.get("MERLIN_LAKE", "lake"))
        assert checked["status"] == "kernel_checked"
