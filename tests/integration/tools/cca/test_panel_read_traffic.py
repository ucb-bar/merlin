"""Retrospective static analysis on the original, separately pinned panel receipts."""

import json
import os
from pathlib import Path

import pytest

from merlin.common.digest import sha256_file
from merlin.compiler.lower.checks import check_schedules
from merlin.compiler.target.common.loops.scf_commands import read_schedules
from merlin.contracts import load_design
from merlin.tools.cca import advice, counted, lifting

WIDEN = "e22a0a7891e5cd9f60d963d9fe5d930758f1f1617a5eb430ce0ce6aa93c33f07"
OVERLAP = "0027dc96410d2cc4d280b9a6984855d8b6468401e817af6c9832495be7a2217c"


def _read(path, digest):
    assert sha256_file(path) == digest
    return json.loads(path.read_bytes())


def _project(design, archive, folder, side):
    root = folder / "compile"
    metadata = json.loads((root / "command-schedules.json").read_bytes())
    commands = root / metadata["commands"]
    assert sha256_file(commands) == metadata["commands_sha256"] == side["commands_sha256"]
    assert metadata["design_sha256"] == archive["design_sha256"]
    # Rerun current checks on the IR. The old timing bound a different spec digest.
    text = commands.read_text()
    checks = check_schedules(None, text, design)
    routine, = read_schedules(text).values()
    assert checks.keys() == metadata["routines"].keys()
    summary = advice._summary(counted._project(routine, design, 100_000))
    traffic = summary["read_traffic"]
    elf = lifting.load_elf(folder / "forward.elf")
    report = _read(folder / "spike-timing.json", side["timing_sha256"])
    assert elf.sha256 == side["elf_sha256"] == report["elf_sha256"]
    for index, arg in enumerate(routine.args):
        if arg.access == "read":
            assert elf.symbols[f"merlin_arg{index}"] % traffic["base_alignment_assumed"] == 0
    static, observed = traffic["aligned"], report["feature_counts"]
    assert static["payload_bytes"] == summary["bytes"] == observed["target.requested_read_bytes"]
    assert static["packet_bytes"] == observed["device.requested_read_bytes"]
    return summary


@pytest.mark.skipif(not os.getenv("MERLIN_TEST_WIDEN_PANEL"), reason="set MERLIN_TEST_WIDEN_PANEL to the saved panel directory with dense.widen_loads-measured.json and "
                    "dense.overlap_loads-measured.json (not distributed with the repository)")
def test_all_arms_and_physical_tradeoffs():
    root = Path(os.environ["MERLIN_TEST_WIDEN_PANEL"])
    design = load_design(Path("examples/designs/gemmini/spec"))
    widening = _read(root / "dense.widen_loads-measured.json", WIDEN)
    overlap = _read(root / "dense.overlap_loads-measured.json", OVERLAP)
    assert widening["design_sha256"] == overlap["design_sha256"]
    assert len(widening["cases"]) == len(overlap["cases"]) == 9
    costs = []
    for i, (case, pair) in enumerate(widening["cases"].items()):
        other = overlap["cases"][case]
        assert pair["after"] == other["before"]
        sides = {"reuse": pair["before"], "wide": pair["after"], "overlap": other["after"]}
        before, wide, early = (
            _project(design, widening, root / name / f"candidate/{i:03}", side)
            for name, side in sides.items()
        )
        change = advice.checked_effect("fewer_requests_same_bytes", before, wide)
        delta = change["aligned_read_change"]["delta"]
        assert not delta["payload_bytes"] and delta["packets"] < 0
        costs.append((delta["packet_bytes"], pair["rtl_delta"]))
        shift = advice.checked_effect("smaller_first_compute_prefix", wide, early)
        diff = shift["aligned_read_change"]["delta"]
        assert not diff["packet_bytes"] and not diff["packets"]
        assert (diff["prefix_packet_bytes"] < 0) == (other["rtl_delta"] < 0)
    assert [cycles for change, cycles in costs if change == 128] == [11, 14, -50]
