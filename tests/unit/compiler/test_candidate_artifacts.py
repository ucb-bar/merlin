import json
from pathlib import Path

import pytest

from merlin.contracts import load_design
from merlin.testgen import generate_matmul
from merlin.testgen.capsules.proofs import write_program_evidence


def test_program_proofs_are_bound_to_source_and_preserve_existing_output(tmp_path):
    from merlin.common.digest import sha256_text

    spec = Path(__file__).resolve().parents[3] / "examples/designs/gemmini/spec"
    design = load_design(spec)
    text = generate_matmul(design, "partial_tiles")["program"]
    dst = tmp_path / "evidence"
    matches = write_program_evidence(design, text, 12, dst, None, "lake")
    index = json.loads((dst / "index.json").read_text())
    assert index["program_sha256"] == sha256_text(text)
    assert index["design_sha256"] == design.sha256
    assert {(row["section"], row["index"]) for row in index["links"]} == {
        (kind, i) for kind in ("regions", "partitions") for i in range(len(matches[kind]))}
    for link in index["links"]:
        proof = index["proofs"][link["proof"]]
        assert proof["status"] == "emitted"
        assert sha256_text((dst / proof["file"]).read_text()) == link["proof"]
        assert link["entry"] in (dst / link["graph"]).read_text()
    with pytest.raises(FileExistsError):
        write_program_evidence(design, text, 12, dst, None, "lake")
