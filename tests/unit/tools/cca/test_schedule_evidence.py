"""Exercise schedule evidence and its refusal boundaries without an installed simulator."""

import json
from copy import deepcopy

import pytest

from merlin.common.digest import canonical_sha256, sha256_file
from merlin.contracts import load_design
from merlin.contracts.isa.command_binding import binding_document
from merlin.contracts.numerics.declarations import BinaryFloat
from merlin.tools.cca import api, feedback
from merlin.tools.cca.analysis import analyze, compare_observations
from merlin.tools.cca.lifting import load_target
from merlin.tools.cca.workloads import BlockInterface, check_contract
from tests.unit.tools.cca.test_analysis import _event, _lift
from tests.unit.tools.cca.test_mx_dataflow import MX, _facts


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


def test_unresolved_read_evidence_distinguishes_coverage_from_completion():
    from merlin.tools.cca.schedule import storage_history

    first = _event(0, read=True)
    pending = _event(1, load=True)
    pending["effects"]["issues"] = "port"
    narrow = _event(3, load=True, row=24)
    narrow["effects"]["local_writes"][0]["columns"] = 2
    unknown = _event(5, read=True, row=24)
    del unknown["effects"]["local_reads"][0]["columns"]
    stream = [first, pending, _event(2, read=True), narrow, _event(4, read=True, row=24), unknown]
    stream.extend(_event(i, read=True, row=32) for i in range(6, 27))
    evidence = storage_history(stream)["local_dependencies"]
    assert evidence["unresolved_reads"] == 25 and not evidence["producer_read_pairs"]
    examples = evidence["unresolved_examples"]
    assert len(examples) == 16
    assert [(item["consumer"], item["reason"]) for item in examples[:4]] == [
        (0, "missing_producer"), (2, "completion_unproved"), (4, "width_unproved"), (5, "unknown_footprint"),
    ]
    assert examples[2]["read"]["rows"] == [24, 28]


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


def _connected_mx(design):
    opts = {"block": 32, "seed": "zero", "policy_sha256": canonical_sha256(design.numerics)}
    mm = opts | {"operation": "mx_matmul", "tensors": [
        tensor("a", [64, 64], "e4m3"), tensor("as", [64, 2], "e8m0", packing={"order": [1, 0], "tile": [1, 1]}),
        tensor("b", [64, 64], "e4m3"), tensor("bs", [2, 64], "e8m0"), tensor("c", [64, 64], "bf16", "write")]}
    rq = opts | {"operation": "mx_requantize", "tensors": [
        tensor("c", [64, 64], "bf16"), tensor("q", [64, 64], "e4m3", "write"),
        tensor("qs", [64, 2], "e8m0", "write", packing={"order": [1, 0], "tile": [1, 1]})]}
    mm2 = deepcopy(mm)
    for arg, name in zip(mm2["tensors"], ("q", "qs", "b", "bs", "out")):
        arg["name"] = name
    return {"operation": "connected", "nodes": [mm, rq, mm2], "outputs": ["out"]}


def test_connected_mx_graph_checks_both_codes_and_scale_edges():
    design = load_design(MX / "spec")
    graph = _connected_mx(design)
    interface = BlockInterface.selected(design, binding_document(MX / "spec"))
    _, rq, mm2 = graph["nodes"]
    check_contract(graph, interface=interface)
    with pytest.raises(ValueError, match="observable"):
        check_contract(graph | {"outputs": ["c"]}, interface=interface)
    mm2["tensors"][1]["packing"]["order"] = [0, 1]
    with pytest.raises(ValueError, match="mismatch"):
        check_contract(graph, interface=interface)
    rq["tensors"][2]["shape"] = [2, 64]
    with pytest.raises(ValueError, match="scale"):
        check_contract(rq, interface=interface)


def test_changed_block_design_requires_its_own_numerical_and_conversion_bindings():
    design = deepcopy(load_design(MX / "spec"))
    binding = binding_document(MX / "spec")
    protocol = binding["dataflow"]["protocol"]
    for view in (design.numerics, design.software, design.application, design.isa, design.configuration):
        view["target"] = "other_array"
    profile = design.numerics["policy"]
    projection, = [row for row in profile["projection_formats"] if row["name"] == profile["selected_projection"]]
    projection["operand"]["name"] = protocol["format"] = design.numerics["formats"]["operand"]["name"] = "alt.raw"
    protocol["encoding"] = "E5M2"
    protocol["outputs"] = {"0": "tiled E5M2", "3": "FP16"}
    # Change the matrix accumulator and readout. The independent lane unit still consumes BF16.
    design.numerics["formats"]["fp16"] = BinaryFloat("fp16.raw", 5, 10, 15).record()
    for rule in design.numerics["reductions"].values():
        rule.update(accumulator="fp16", result="fp16")
    design.numerics["readouts"]["raw"].update(input="fp16", output="fp16")
    for row in design.software["mappings"].values():
        row["result"]["readout"]["dtype"] = "fp16.raw"
    profile["operand_scale"]["codec"] = protocol["scale_encoding"] = "Alternate"
    with pytest.raises(ValueError, match="operand bit layout"):
        BlockInterface.selected(design, binding)
    design.numerics["formats"]["operand"] = BinaryFloat("alt.raw", 5, 2, 15).record()
    incompatible = deepcopy(design)
    incompatible.numerics["formats"]["bf16"] = design.numerics["formats"]["fp16"]
    with pytest.raises(ValueError, match="BF16 lane operations"):
        incompatible.validate()
    design.validate()
    interface = BlockInterface.selected(design, binding)
    _, conversion, _ = _connected_mx(design)["nodes"]
    with pytest.raises(ValueError, match="dtypes"):
        check_contract(conversion, interface=interface)
    conversion["tensors"][0]["dtype"] = "fp16"
    conversion["tensors"][1]["dtype"] = "e5m2"
    conversion["tensors"][2]["dtype"] = "alternate"
    assert check_contract(conversion, interface=interface) == {"fp16": 2, "e5m2": 1, "alternate": 1}
    protocol["commands"] = {k: v for k, v in protocol["commands"].items() if v.get("action") != "requantize"}
    with pytest.raises(ValueError, match="requantizer"):
        check_contract(conversion, interface=BlockInterface.selected(design, binding))
    profile["initial_accumulator"] = dict.fromkeys(profile["initial_accumulator"], "unspecified")
    with pytest.raises(ValueError, match="initial accumulator"):
        BlockInterface.selected(design, binding)
    del profile["initial_accumulator"]
    with pytest.raises(ValueError, match="initial accumulator"):
        BlockInterface.selected(design, binding)


def test_mx_declarations_need_explicit_matching_spec_and_binding(tmp_path):
    spec = MX / "spec"
    target = load_target(spec, _facts())
    graph = _connected_mx(load_design(spec))
    lift = _lift([], spec=target.spec["sha256"])
    lift["target"]["effect_identity"] = target.effect_identity
    lift["target"]["spec"]["path"] = str(tmp_path / "untrusted")
    (tmp_path / "lifted.json").write_text(json.dumps(lift))
    contract = tmp_path / "graph.json"
    contract.write_text(json.dumps(graph))
    with pytest.raises(ValueError, match="contract-spec"):
        api.analyze(tmp_path, tmp_path, contract=contract)
    opts = dict(contract=contract, contract_spec=spec)
    result = api.analyze(tmp_path, tmp_path, **opts)
    assert result["candidate"]["declared_contract"] == graph
    saved, catalog = tmp_path / "analysis.json", tmp_path / "bank.json"
    row = dict(analysis=saved.name, analysis_sha256=sha256_file(saved), program_sha256="example",
               scope="example", contract=graph)
    catalog.write_text(json.dumps({"schema": "merlin.cca_expert_catalog", "experts": {"p": row}}))
    comparison = api.analyze(tmp_path, tmp_path / "result", expert_catalog=catalog, expert_id="p", **opts)
    assert comparison["contract_comparison"] == "matching_declared_workloads"
    for key, bad in (("block", 16), ("policy_sha256", "0" * 64), ("seed", "bias")):
        node = graph["nodes"][1]
        old, node[key] = node[key], bad
        catalog.write_text(json.dumps({"schema": "merlin.cca_expert_catalog", "experts": {"p": row}}))
        with pytest.raises(ValueError, match="numerical policy"):
            api.query(expert_catalog=catalog, expert_id="p", contract_spec=spec)
        node[key] = old
    with pytest.raises(ValueError, match="checked compiler schedule"):
        analyze(lift | {"compiler": {"contract": graph, "events": []}})
    lift["target"]["effect_identity"]["binding_sha256"] = "0" * 64
    (tmp_path / "lifted.json").write_text(json.dumps(lift))
    with pytest.raises(ValueError, match="binding differs"):
        api.analyze(tmp_path, tmp_path, **opts)
    lift["target"]["spec"]["sha256"] = "0" * 64
    (tmp_path / "lifted.json").write_text(json.dumps(lift))
    with pytest.raises(ValueError, match="design differs"):
        api.analyze(tmp_path, tmp_path, **opts)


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


def test_shifted_producers_share_one_live_row_and_require_full_coverage():
    from merlin.tools.cca.schedule import storage_history

    def write(start, width, channel=None):
        region = dict(memory="bank", rows=[0, 1], column_start=start, columns=width)
        return {"effects": {"local_writes": [region], "issues": channel}}

    read = {"effects": {"local_reads": [dict(memory="bank", rows=[0, 1], columns=9)]}}
    wait = {"effects": {"completes": "dma"}}
    stream = [write(0, 3), write(3, 3, "dma"), write(6, 3), read, wait, read]
    report = storage_history(stream)
    deps = report["local_dependencies"]
    assert deps["unresolved_reads"] == 1
    assert deps["unresolved_examples"][0]["reason"] == "completion_unproved"
    assert [(e["producer"], e["completion"], e["consumer"]) for e in deps["examples"]] == [
        (0, None, 5), (1, 4, 5), (2, None, 5),
    ]
    assert report["lifetimes"]["row_versions_read"] == {"bank": 3}
    assert report["lifetimes"]["peak_live_rows"] == {"bank": 1}
    missing = storage_history([stream[0], stream[2], read])["local_dependencies"]
    assert missing["unresolved_examples"][0]["reason"] == "width_unproved"
    assert not missing["producer_read_pairs"]
    # A partial overwrite preserves both ends, without counting the earlier writer twice.
    split = storage_history([write(0, 9), write(3, 2), read])["local_dependencies"]
    assert split["producer_read_pairs"] == {"bank": 2}
    collision = storage_history([write(0, 9, "dma"), write(3, 2), wait, read])
    assert collision["local_dependencies"]["unresolved_reads"] == 1
