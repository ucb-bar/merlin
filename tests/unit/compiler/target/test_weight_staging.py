"""Replay the weight staging proposal against independently reconstructed products."""

from copy import deepcopy
from dataclasses import replace

import pytest

from merlin import library
from merlin.compiler.schedule.commands.ir import Const, Loop, concretize, instances
from merlin.compiler.target.common.loops.scf_commands import print_schedules, read_schedules
from merlin.compiler.target.systolic.dense.passes import overlap_loads, widen_loads
from merlin.compiler.target.systolic.dense.products import resolve
from merlin.compiler.target.systolic.dense.weight_staging import stage_weights
from merlin.tools.cca import advice, feedback
from merlin.verification.schedule import ScheduleError
from tests.unit.compiler.target.test_dense_products import GEMMINI, planned


def panel(k, m=1):
    return overlap_loads(widen_loads(planned(m, k, 80), GEMMINI), GEMMINI)


def commands(text):
    return [(call.instr, concretize(call, env)) for call, env in instances(read_schedules(text)["p"])]


@pytest.mark.parametrize("k", [32, 48, 64, 70, 257])
def test_paired_weight_staging(k):
    before = panel(k)
    after = stage_weights(before, GEMMINI)
    assert before != after == stage_weights(after, GEMMINI)
    library.judge("dense.stage_weights", before, after, GEMMINI)
    x, y = commands(before), commands(after)
    assert len(x) == len(y)
    def logical(stream, role):
        return [{key: v for key, v in args.items() if key != {"weight_load": "row", "preload": "weight_row"}.get(role)}
                for name, args in stream if name == role]

    for role in ("lhs_load", "weight_load", "preload", "compute", "store"):
        assert logical(x, role) == logical(y, role)
    first_compute = next(i for i, (op, _) in enumerate(y) if op == "compute")
    initial = [a["block0"] for op, a in y[:first_compute] if op == "weight_load"]
    assert initial == [a["block0"] for op, a in x if op == "weight_load" and a["block0"] < 2]
    assert set(initial) == {0, 1}
    for op, args in y:
        if op in ("weight_load", "preload"):
            address = args["row" if op == "weight_load" else "weight_row"]
            assert address // 4096 == 2 + args["block0"] % 2


def test_unavailable_slots_and_non_matching_loops_are_unchanged():
    before = panel(70)
    for banks in (None, 1, 2, 3, 128):
        design = deepcopy(GEMMINI)
        design.software["memories"]["scratchpad"]["banks"] = banks
        assert stage_weights(before, design) == before
    for mapping in (None, "interleaved_rows"):
        design = deepcopy(GEMMINI)
        design.software["memories"]["scratchpad"]["bank_mapping"] = mapping
        assert stage_weights(before, design) == before
    for other in (panel(16), panel(70, 17)):
        assert stage_weights(other, GEMMINI) == other


def test_checker_rejects_consumer_left_in_another_bank():
    before = panel(70)
    staged = read_schedules(stage_weights(before, GEMMINI))["p"]

    def corrupt(body):
        for op in body:
            if isinstance(op, Loop):
                yield replace(op, body=tuple(corrupt(op.body)))
            elif op.instr == "preload":
                yield replace(op, args=tuple((k, Const(0) if k == "weight_row" else v) for k, v in op.args))
            else:
                yield op

    broken = print_schedules({"p": replace(staged, body=tuple(corrupt(staged.body)))})
    with pytest.raises(ScheduleError):
        library.judge("dense.stage_weights", before, broken, GEMMINI)


def test_probe_requires_equal_traffic_and_product_order():
    before = panel(70)
    plan = advice._summary_for(before, "p", resolve(GEMMINI), 1000, bank_rows=4096)
    probe, = [r for r in advice._probes(before, "p", GEMMINI, plan, 1000) if r["id"] == "dense.stage_weights"]
    assert probe["status"] == "checked" and probe["effect"] == "observed"
    assert probe["benefit"] == "unmeasured"
    for key in ("loads", "bytes", "product_order"):
        assert advice._effect(probe["probe"], plan, probe["after"] | {key: None}) == "coverage_changed"
    assert advice._effect(probe["probe"], plan, plan) == "not_observed"
    a = dict(requests=2, rows_per_band=4096, request_multiset="a", placement_multiset="p",
             band_sequence={"changes": 0})
    b = a | dict(band_sequence={"changes": 1})
    assert not feedback.staging_delta(a, b)["direction_observed"]
    assert feedback.staging_delta(a, b | dict(placement_multiset="q"))["direction_observed"]
    with pytest.raises(ValueError, match="identical weight"):
        feedback.staging_delta(a, b | dict(request_multiset="b"))


def test_public_focus_ranks_runtime_and_respects_the_review_budget(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from merlin.common.digest import sha256_text

    profiles, programs = {}, {}
    for case, text, cycles in (("large", planned(17, 256, 64), 10000),
                               ("short", panel(64), 1000), ("long", panel(70), 2000)):
        folder = tmp_path / case
        output = folder / "compile"
        output.mkdir(parents=True)
        (output / "command-schedules.json").write_text(json.dumps({"commands": "commands.mlir"}))
        (output / "commands.mlir").write_text(text)
        profiles[case] = {"report": str(folder / "report.json"), "estimated_cycles": cycles,
                          "executed_command_schedule": True}
        programs[case] = {"invocations": [{"symbol": "p"}], "commands_sha256": sha256_text(text)}

    monkeypatch.setattr(advice.api, "load_target", lambda *_: SimpleNamespace(spec={"path": "design"}))
    monkeypatch.setattr(advice, "load_design", lambda _: GEMMINI)
    monkeypatch.setattr(advice, "_executed", lambda folder, grade, case: programs[case])
    grade = {"metrics": {"profile_by_program": profiles}}
    assert advice.focus(grade, None, None) == "large"
    assert advice.focus(grade, None, None, limit=100) == "long"
    profiles.pop("large")
    assert advice.focus(grade, None, None) == "long"
