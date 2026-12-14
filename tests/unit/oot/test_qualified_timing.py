import json

import pytest

from merlin.common.digest import sha256_file
from merlin.oot.grading import panel, run


def test_qualified_timing_checks_complete_roster_and_elf_identity(tmp_path):
    catalog = tmp_path / "panel.json"
    catalog.write_text(json.dumps({"families": {"convolution": ["window", "strided"]}}))
    engine = {"pinned": True, "build": "test"}
    receipt = tmp_path / "baseline.json"
    outcomes = []
    for index, name in enumerate(("window", "strided"), start=1):
        elf = tmp_path / f"{name}.elf"
        elf.write_bytes(name.encode())
        digest = sha256_file(elf)
        timing = tmp_path / f"{name}.json"
        timing.write_text(json.dumps({"execution_completed": True, "timing_complete": True,
                                      "estimated_cycles": index, "elf_sha256": digest}))
        outcomes.append(run.Outcome(name, "convolution", {}, True, cycles=index, elf=str(elf), sha256=digest,
                                    profile={"report": str(timing)}))
    options = {"catalog": catalog, "family": "convolution", "engine": engine}
    with pytest.raises(ValueError, match="cover every case"):
        panel.publish_qualified_baseline(receipt, outcomes=outcomes[:1], **options)
    assert not receipt.exists()
    panel.publish_qualified_baseline(receipt, outcomes=outcomes, **options)
    read = {"panel_sha256": sha256_file(catalog), "family": "convolution", "engine": engine}
    assert panel.qualified_baseline(receipt, **read)["strided"]["cycles"] == 2
    with pytest.raises(ValueError, match="different timing panel, engine, or protocol"):
        panel.qualified_baseline(receipt, **(read | {"engine": {"pinned": True, "build": "other"}}))
    outcomes[1].cycles = 1
    with pytest.raises(ValueError, match="evidence differs"):
        panel.publish_qualified_baseline(receipt, outcomes=outcomes, **options)
