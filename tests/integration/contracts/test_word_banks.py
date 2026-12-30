"""Tie every archived device image to per-word bank hazards and independent arithmetic."""

import os
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from merlin.verification.application_images import inventory
from merlin.common.digest import sha256_bytes, sha256_file, write_pretty_json
from merlin.contracts import load_design
from merlin.tools.cca.analysis import analyze
from merlin.tools.cca.lifting import load_target
from tests.integration.contracts.word_replay import (
    PINS,
    SPEC,
    emit,
    frame,
    model,
    overwrite,
    padded,
    recover,
)

pytestmark = pytest.mark.skipif(not os.getenv("MERLIN_TEST_WORD_ARCHIVE"),
                                reason="set MERLIN_TEST_WORD_ARCHIVE to the whole-model capture archive (not distributed with the repository), "
                                       "MERLIN_CIRCT_FACTS and MERLIN_IMAGE_RUNNER")


def _interlocks(log):
    """Kanata tracks the wait stage before issue, including explicit delays and channel waits."""
    clock = 0
    starts, names, hazards = {}, {}, {}
    for line in log.read_text().splitlines():
        row = line.split("\t")
        if row[0] == "C":
            clock += int(row[1])
        if row[0] == "L":
            pc, text = row[3].split(":", 1)
            assert int(pc) == int(row[1])
            names[int(pc)] = text.strip().split()[0]
        if row[0] == "S" and row[3] == "wait":
            starts[int(row[1])] = clock
        if row[0] == "E" and row[3] == "wait":
            pc = int(row[1])
            if names[pc] in ("delay", "dma.wait") or names.get(pc - 1) == "delay":
                continue
            if clock > starts[pc]:
                hazards[pc] = clock - starts[pc]
    return hazards


def test_archived_issue_distances(tmp_path):
    images, report = inventory(Path(os.environ["MERLIN_TEST_WORD_ARCHIVE"]), PINS["index_sha256"])
    target = load_target(SPEC, Path(os.environ["MERLIN_CIRCT_FACTS"]) / "atlas")
    design = load_design(SPEC)
    totals = Counter()
    checked = {}
    for key, item in images.items():
        folder = tmp_path / key[:10]
        folder.mkdir()
        words, trace = recover(item, target)
        analysis = analyze(trace)
        assert not analysis["barriers"]
        timing = analysis["bank_timing"]
        predicted = {r["pc"]: r["stalls"] for r in timing["checks"] if r["bank"]["blocked_by"]}
        history = analysis["transfer_history"]
        assert not history["pending_loads"] and not history["pending_stores"]
        assert all(x["consumers"] and x["logical_ranges"] for x in history["loads"])
        data = frame(item)
        strict, _ = model(folder / "strict", item.binary, data)
        assert strict["error"].startswith(f"#{min(predicted)} ") and "VmemBank" in strict["error"]
        run, dram = model(folder / "interlocked", item.binary, data, interlocked=True)
        assert not run["error"] and dram == data.expected
        assert _interlocks(folder / "interlocked/schedule.log") == predicted
        candidate = emit(folder / "padded.bin", padded(words, timing, design.isa))
        _, edited = recover(replace(item, binary=candidate), target)
        assert edited["bank_timing"]["status"] == "no_conflict"
        after, dram = model(folder / "padded", candidate, data)
        assert not after["error"] and dram == data.expected
        assert after["cycles"] == run["cycles"]
        totals.update(predicted.values())
        checked[key] = {"expected": sha256_bytes(data.expected), "input": sha256_bytes(data.initial),
                        "cycles": run["cycles"], "words": len(words), "padded": sha256_file(candidate),
                        "model_error": strict["error"], "stalls_by_pc": {str(k): v for k, v in predicted.items()}}
    write_pretty_json(tmp_path / "checked.json", {**report, "images": checked, "design_sha256": design.sha256})
    assert len(checked) == 23 and sum(x["words"] for x in checked.values()) == 10162
    assert totals == {27: 476, 28: 45}


def test_completed_writes_can_feed_wrong_operands(tmp_path):
    images, _ = inventory(Path(os.environ["MERLIN_TEST_WORD_ARCHIVE"]), PINS["index_sha256"])
    target = load_target(SPEC, Path(os.environ["MERLIN_CIRCT_FACTS"]) / "atlas")
    item, = (q for q in images.values() if len(q.inputs) == 2)
    words, _ = recover(item, target)
    program = emit(tmp_path / "overwrite.bin", overwrite(words))
    _, trace = recover(replace(item, binary=program), target)
    analysis = analyze(trace)
    assert not analysis["barriers"] and analysis["bank_timing"]["status"] == "no_conflict"
    a, b = analysis["transfer_history"]["loads"]
    assert a["overwritten_before_bound_read"] == b["event"] and not a["consumers"]
    assert len(b["consumers"]) == 2
    data = frame(item)
    for interlock in (False, True):
        run, dram = model(tmp_path / str(interlock), program, data, interlocked=interlock)
        assert not run["error"] and dram != data.expected and dram == data.alternate


@pytest.mark.parametrize(("page", "gap", "stalls"), [
    (0, None, 31), (64, None, 0), (512, None, 31), (384, None, None), (0, 29, 1), (0, 30, 0),
])
def test_scalar_bank_after_vector_read(tmp_path, page, gap, stalls):
    from merlin.contracts.isa.encoding import encode
    from merlin.tools.cca.images import load_image
    from merlin.tools.cca.lifting import lift
    from tests.integration.contracts.word_replay import Frame

    design = load_design(SPEC)
    target = load_target(SPEC, Path(os.environ["MERLIN_CIRCT_FACTS"]) / "atlas")
    ops = [("LUI", {"rd": 9, "upper_immediate": page}),
           ("VLOAD", {"destination": 0, "rs1": 0, "immediate": 0})]
    if gap is not None:
        ops.append(("DELAY", {"cycles": gap}))
    ops.extend([("LW", {"rd": 10, "rs1": 9, "immediate": 1024}), ("DELAY", {"cycles": 40}), ("ECALL", {})])
    code = emit(tmp_path / "scalar.bin", [encode(design.isa["instructions"], *op) for op in ops])
    report = lift(load_image(code), target, entry=0)["bank_timing"]
    run, _ = model(tmp_path / "strict", code, Frame(0x90000000, bytes(64), bytes(64), None))
    if stalls is None:
        assert "past the end" in run["error"] and report["status"] == "unresolved"
    else:
        assert report["checks"][1]["stalls"] == stalls
        assert ("VmemBank" in (run["error"] or "")) == bool(stalls)
        if not stalls:
            assert not run["error"]
