"""Exercise schedule evidence and its refusal boundaries without an installed simulator."""

import json
from copy import deepcopy

import pytest

from merlin.common.digest import sha256_file
from merlin.tools.cca import api, feedback
from merlin.tools.cca.analysis import analyze, compare_observations
from merlin.tools.cca.workloads import check_contract
from tests.unit.tools.cca.test_analysis import _event, _lift


def test_loop_replication_requires_a_stable_multi_site_period():
    events = [_event(i) | {"pc": 4 * (i % 4), "name": ("LOAD", "DOT")[i % 2], "form": "block"}
              for i in range(12)]
    lift = _lift(events)
    lift["loops"] = [{"id": 0, "header": 0, "parent": None, "commands": 12, "iterations": 3}]
    row, = analyze(lift)["schedule"]["replicated_bodies"]
    assert row["copies_per_body"] == row["commands_per_copy"] == 2
    events[9]["form"] = "different"
    assert not analyze(lift)["schedule"]["replicated_bodies"]
    for event in events:
        event.update(pc=0, name="DOT", form="block")
    lift["loops"][0]["iterations"] = 12
    assert not analyze(lift)["schedule"]["replicated_bodies"]


def test_alternating_slots_need_overlapping_lifetimes_and_intact_reads():
    events = []
    for index, (load, row) in enumerate(((1, 0), (1, 4), (0, 0), (1, 0), (0, 4), (1, 4), (0, 0), (0, 4))):
        events.append(_event(index, load=load, read=not load, row=row, address=128 + 4 * row))
    lift = _lift(events)
    lift["program"]["buffers"]["weight"]["bytes"] = 32
    record = analyze(lift)["schedule"]
    alt, = record["alternating_buffers"]
    assert alt["loads"] == [0, 1, 3, 5] and alt["last_reads"] == [2, 4, 6, 7]
    assert record["coverage"]["physical_overlap"] == "unestablished"
    assert record["local_dependencies"]["producer_read_pairs"] == {"banked": 4}
    events[4]["effects"] = {"unknown": "opaque write"}
    record = analyze(lift)["schedule"]
    assert not record["alternating_buffers"]
    assert record["local_dependencies"]["unresolved_reads"] == 1


def tensor(name, shape, dtype="i8", access="read", **extra):
    return dict(name=name, shape=shape, dtype=dtype, access=access, **extra)


def test_checked_convolution_identity_includes_window_seed_and_packing():
    conv = {"operation": "conv2d", "window": {"stride": [2, 2], "padding": [1, 1, 1, 1], "dilation": [1, 1]},
            "seed": "bias", "readout": "full", "tensors": [tensor("x", [1, 7, 9, 16]),
            tensor("w", [3, 3, 16, 19]), tensor("bias", [19], "i32"), tensor("y", [1, 4, 5, 19], "i32", "write")]}
    check_contract(conv)
    packed = deepcopy(conv)
    packed["tensors"][0]["packing"] = {"order": [0, 3, 1, 2], "tile": [1, 1, 1, 16]}
    check_contract(packed)
    side = analyze(_lift([]))
    delta = compare_observations(side | {"declared_contract": conv}, side | {"catalog_contract": packed})
    assert delta["contract_differences"] == ["tensors"]
    assert delta["contract_comparison"] == "different_workload_contracts"
    packed["tensors"][0]["packing"]["tile"][-1] = 3
    with pytest.raises(ValueError, match="packing"):
        check_contract(packed)
    with pytest.raises(ValueError, match="seed"):
        check_contract(conv | {"seed": "accumulator"})
    conv["window"]["stride"][1] = 1
    with pytest.raises(ValueError, match="output dimensions"):
        check_contract(conv)


def test_connected_mx_graph_checks_both_codes_and_scale_edges():
    opts = {"block": 32, "seed": "zero", "policy_sha256": "a" * 64}
    mm = opts | {"operation": "mx_matmul", "tensors": [
        tensor("a", [64, 64], "e4m3"), tensor("as", [64, 2], "e8m0", packing={"order": [1, 0], "tile": [1, 1]}),
        tensor("b", [64, 64], "e4m3"), tensor("bs", [2, 64], "e8m0"), tensor("c", [64, 64], "bf16", "write")]}
    rq = opts | {"operation": "mx_requantize", "tensors": [
        tensor("c", [64, 64], "bf16"), tensor("q", [64, 64], "e4m3", "write"),
        tensor("qs", [64, 2], "e8m0", "write", packing={"order": [1, 0], "tile": [1, 1]})]}
    mm2 = deepcopy(mm)
    for arg, name in zip(mm2["tensors"], ("q", "qs", "b", "bs", "out")):
        arg["name"] = name
    graph = {"operation": "connected", "nodes": [mm, rq, mm2], "outputs": ["out"]}
    check_contract(graph)
    with pytest.raises(ValueError, match="observable"):
        check_contract(graph | {"outputs": ["c"]})
    mm2["tensors"][1]["packing"]["order"] = [0, 1]
    with pytest.raises(ValueError, match="mismatch"):
        check_contract(graph)
    rq["tensors"][2]["shape"] = [2, 64]
    with pytest.raises(ValueError, match="scale"):
        check_contract(rq)


def test_bounded_catalog_queries_use_the_digest_of_the_whole_analysis(tmp_path):
    lift = _lift([_event(i, load=True) for i in range(4)])
    (tmp_path / "lifted.json").write_text(json.dumps(lift))
    api.analyze(tmp_path, tmp_path)
    catalog = tmp_path / "bank.json"
    saved = tmp_path / "analysis.json"
    catalog.write_text(json.dumps({"schema": "merlin.cca_expert_catalog", "experts": {"p": {
        "analysis": saved.name, "analysis_sha256": sha256_file(saved), "program_sha256": "example", "scope": "test"}}}))
    opts = dict(expert_catalog=catalog, expert_id="p", facet="encoding")
    page = api.query(**opts, limit=1)
    assert page["records"][0]["excerpt"]["count"] == 4 and page["analysis_sha256"] == sha256_file(saved)
    assert api.query(**opts, offset=1)["records"] == []
    with pytest.raises(ValueError, match="limit"):
        api.query(**opts, limit=17)
    saved.write_text(saved.read_text() + " ")
    with pytest.raises(ValueError, match="digest"):
        api.query(**opts)


def test_feedback_fails_on_missing_coverage_and_separates_an_unchanged_candidate():
    def arm(count):
        row = {"unique_ranges_sha256": "f" * 64, "footprint_bytes": count}
        return {"host": {"read": {"by_buffer": {"x": row}}, "write": {"by_buffer": {}}}}

    first = arm(64)
    hint = {"family": "operand_residency", "buffer": "x", "candidate": first["host"]["read"]["by_buffer"]["x"],
            "expert": {"footprint_bytes": 32}}
    assert not feedback._mechanism(hint, first, arm(64))["direction_observed"]
    assert feedback._mechanism(hint, first, arm(32))["closed_expert_gap"]
    bad = arm(16)
    bad["host"]["read"]["by_buffer"]["x"]["unique_ranges_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="coverage"):
        feedback._mechanism(hint, first, bad)


def test_pipeline_waits_must_match_each_channel_and_precede_first_use():
    events = []
    for index, (op, row) in enumerate([
        ("load", 0), ("load", 4), ("wait", 0), ("read", 0), ("load", 0),
        ("wait", 4), ("read", 4), ("load", 4), ("wait", 0), ("read", 0), ("wait", 4), ("read", 4),
    ]):
        event = _event(index, load=op == "load", read=op == "read", row=row, address=128 + 4 * row)
        if op != "read":
            event["effects"]["issues" if op == "load" else "completes"] = row // 4
        events.append(event)
    lift = _lift(events)
    lift["program"]["buffers"]["weight"]["bytes"] = 32
    pipeline, = analyze(lift)["schedule"]["pipelines"]
    assert pipeline["all_loads_waited_before_first_read"]
    assert pipeline["completion_edges"][-1] == {"load": 7, "channel": 1, "wait": 10, "first_read": 11}
    assert pipeline["initiation_interval_cycles"] is None
    events[2]["effects"]["completes"] = 1
    assert not analyze(lift)["schedule"]["pipelines"]


def test_equal_request_comparison_reports_placement_and_issue_distance():
    from merlin.tools.cca import schedule

    def view(row, extra=0, *, barrier=False, alias=False):
        load = _event(0, load=True, row=row)
        middle = [_event(i + 1) for i in range(extra)]
        if barrier:
            middle[0]["effects"] = {"unknown": "unmodeled transfer"}
        lifted = _lift([load, *middle, _event(1 + extra, read=True, row=row)])
        if alias:
            lifted["program"]["buffers"]["other"] = dict(lifted["program"]["buffers"]["weight"])
        lifted["target"]["spec"]["local_memories"] = {"banked": {"bank_rows": 4, "rows": 12}}
        return analyze(lifted)["schedule"]

    left = view(0)
    right = view(4, 2)

    def changes(other, count=1):
        return list(schedule._window_changes(left, other, "weight", {"requests": 1}, {"requests": count}))

    hint, = changes(right)
    assert hint["changes"] == ["placement_multiset", "first_use_gap_commands"]
    assert hint["candidate"]["requests_touching_band"] == {"0": 1}
    assert hint["expert"]["requests_touching_band"] == {"1": 1}
    assert hint["expert"]["first_use_gap_commands"]["median"] == 3
    assert changes(view(0, 1))[0]["changes"] == ["first_use_gap_commands"]
    assert not changes(view(0)) and not changes(right, 2)
    assert not changes(view(4, 1, barrier=True)) and not changes(view(4, alias=True))
    right["load_windows"]["weight"]["banked"]["request_multiset"] = "different"
    assert not changes(right)


def test_load_windows_distinguish_equal_band_histograms_and_bound_queries(tmp_path):
    def lift(order):
        events = []
        for i, row in enumerate(order):
            events.extend([_event(2 * i, load=True, row=row), _event(2 * i + 1, read=True, row=row)])
        image = _lift(events)
        image["target"]["spec"]["local_memories"] = {"banked": {"bank_rows": 4, "rows": 8}}
        return image

    grouped, striped = lift([0, 0, 4, 4]), lift([0, 4, 0, 4])
    left, right = [analyze(x)["schedule"]["load_windows"]["weight"]["banked"] for x in (grouped, striped)]
    for key in ("requests_touching_band", "placement_multiset", "first_use_gap_commands"):
        assert left[key] == right[key]
    assert left["band_sequence"] == {"changes": 1, "longest_run": 2}
    assert right["band_sequence"] == {"changes": 3, "longest_run": 1}
    (tmp_path / "lifted.json").write_text(json.dumps(striped))
    api.analyze(tmp_path, tmp_path)
    saved, catalog = tmp_path / "analysis.json", tmp_path / "catalog.json"
    catalog.write_text(json.dumps({"schema": "merlin.cca_expert_catalog", "experts": {"p": {
        "analysis": saved.name, "analysis_sha256": sha256_file(saved), "program_sha256": "example", "scope": "test"}}}))
    page = api.query(expert_catalog=catalog, expert_id="p", facet="load_windows")
    assert page["records"][0]["excerpt"]["band_sequence"] == right["band_sequence"]
    grouped["status"]["assumptions"] = ["conditional"]
    assert not analyze(grouped)["schedule"]["load_windows"]
    del striped["target"]["spec"]["local_memories"]["banked"]["rows"]
    assert not analyze(striped)["schedule"]["load_windows"]
