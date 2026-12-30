"""Projection-level checks for a full reduction and two archived shared-weight implementations."""

import os
from pathlib import Path

import pytest

from merlin.common.digest import write_pretty_json
from merlin.contracts import load_design

pytestmark = pytest.mark.skipif(not os.getenv("MERLIN_TEST_PROJECTION"), reason="set MERLIN_TEST_PROJECTION to the captured application directory (not distributed with the repository), "
                                "MERLIN_TEST_MXQ_PACKAGE to the mxq package of MXQuant and MERLIN_TEST_MX_CHAIN to a "
                                "gemmini-rocc-tests checkout")


@pytest.fixture(scope="module")
def inputs(tmp_path_factory):
    from tests.integration.contracts.projection_reference import projection

    folder = tmp_path_factory.mktemp("projection")
    root = Path(os.environ["MERLIN_TEST_PROJECTION"]).resolve()
    design = load_design("examples/designs/mx_gemmini/spec")
    report = projection(root, design, folder)
    write_pretty_json(folder / "reference.json", report)
    return folder, root, design, report


def test_projection(inputs):
    _, _, _, report = inputs
    assert report["wrong"] == {16: 0, 32: 442}
    assert report["isolation"]["updates"] == 128
    assert report["isolation"]["payload_bytes"] == 2 * report["isolation"]["source_bytes"]


@pytest.mark.parametrize(("name", "step"), [("direct", 0), ("blocked", 64), ("corrupt", 0)])
def test_full_reduction(inputs, tmp_path, name, step):
    from tests.integration.contracts.projection_replay import check_full, execute

    folder, _, design, ref = inputs
    trace, text, table, identity = execute(tmp_path, folder, ref, name, step=step)
    errors = ref["scale_mutation"] if name == "corrupt" else []
    check_full(trace, text, table, step or 128, errors)
    write_pretty_json(tmp_path / "checked.json", {
        **identity, "design": design.sha256, "commands": len(trace), "step": step or 128,
        "words": 65536, "mutated": errors,
    })


@pytest.mark.parametrize("arm", ["paired", "separate"])
def test_archived_continuation(inputs, tmp_path, arm):
    from tests.integration.contracts.projection_replay import execute
    from tests.integration.contracts.projection_tiles import PINS, archived, reconcile

    folder, root, design, ref = inputs
    obj, commands = archived(root, arm)
    trace, text, symbols, identity = execute(tmp_path, folder, ref, arm, obj=obj)
    for step, wrong in ref["wrong"].items():
        calls = 2048 // step
        assert (f"step={step} forward_calls={calls} partial_words={512 * calls} "
                f"partial_wrong=0 host_sum_wrong=0 reduction_wrong={wrong}") in text
    report, (i, changed) = reconcile(design, commands, trace, symbols, folder)
    altered = [*trace[:i], changed, *trace[i + 1:]]
    with pytest.raises(ValueError, match="rs1_accumulate"):
        reconcile(design, commands, altered, symbols, folder)
    write_pretty_json(tmp_path / "checked.json", {
        **identity, **report, "design": design.sha256, "archive": PINS[arm],
        "columns": [2032, 2048], "errors": ref["wrong"], "calls": 192, "changed_control_refused": True,
    })
