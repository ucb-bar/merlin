"""Optimization evidence must follow declared memory effects and complete path scope."""

import json

import pytest

from merlin.infra.artifacts import file_sha256
from merlin.tools.cca import api
from merlin.tools.cca.analysis import analyze, compare, compare_observations


def _event(seq, *, read=False, load=False, address=128, row=16, config=0):
    region = {"field": "tile", "memory": "banked", "rows": [row, row + 4], "columns": 4, "storage_fact": "rtl"}
    event = {"seq": seq, "pc": 4 * seq, "name": "DECODED", "operands": {}, "effects": {
        "local_reads": [region] if read else [], "local_writes": [region] if load else [],
        "host_writes": {"ranges": []},
    }}
    if load:
        event["effects"]["copy"] = {"host_ranges": [[address, address + 16]], "configuration": {"scale": config}}
    return event


def _lift(events, *, address=128, spec="same"):
    return {
        "events": events,
        "sites": [{"pc": e["pc"], "source": "example.S:1", "loops": [0]} for e in events],
        "program": {"kind": "elf", "sha256": "example", "buffers": {"weight": {"address": address, "bytes": 16}}},
        "status": {"reason": "returned from the entry", "commands": len(events)},
        "target": {"spec": {"sha256": spec}, "effect_identity": {"binding_sha256": "binding", "facts_sha256": "facts"}},
    }


def _candidate():
    return _lift([_event(0, load=True), _event(1, read=True), _event(2),
                  _event(3, load=True), _event(4, read=True)])


def test_scalar_store_invalidates_only_the_overlapping_local_copy():
    candidate = _candidate()
    store = {"pc": 7, "memory": "banked", "rows": [20, 21]}
    candidate["events"][2]["local_writes_since_previous"] = [store]
    assert analyze(candidate)["observations"]
    store["rows"] = [19, 20]
    assert not analyze(candidate)["observations"]


def test_identifies_expert_reuse_with_different_host_and_local_addresses():
    expert = _lift([_event(0, load=True, address=1024, row=40), _event(1, read=True, row=40),
                    _event(2, read=True, row=40)], address=1024)
    result = compare(_candidate(), expert)
    assert result["opportunities"][0]["candidate_loads"] == [0, 3]
    assert result["opportunities"][0]["expert_loads"] == [0]
    assert result["opportunities"][0]["logical_ranges"] == (("weight", 0, 16),)
    assert result["contract_comparison"] == "unestablished"
    assert result["opportunities"][0]["status"] == "hypothesis"
    assert result["candidate"]["observations"][0]["evidence"][0]["source"] == "example.S:1"
    assert compare(_candidate(), {**expert, "target": {"spec": {"sha256": "other"}}})["opportunities"] == []
    expert["status"]["truncated"] = True
    assert compare(_candidate(), expert)["opportunities"][0]["status"] == "partial_observation"


@pytest.mark.parametrize("intervening", ["host_write", "relative_host_write", "scalar_store", "unknown_effect",
                                         "local_overwrite", "scale_change"])
def test_refuses_redundancy_when_value_or_storage_history_changes(intervening):
    candidate = _candidate()
    events = candidate["events"]
    hit = events[2]
    if intervening == "host_write":
        hit["effects"]["host_writes"] = {"ranges": [[140, 148]]}
    elif intervening == "relative_host_write":
        hit["effects"]["host_writes"] = {"ranges": [[-32, -16]], "relative_to": "the initial stack pointer"}
    elif intervening == "scalar_store":
        hit["host_writes_since_previous"] = [{"pc": 6, "range": [129, 131]}]
    elif intervening == "unknown_effect":
        hit["effects"] = {"unknown": "opaque command"}
    elif intervening == "local_overwrite":
        hit["effects"]["local_writes"] = [{"memory": "banked", "rows": [19, 21]}]
    else:
        events[3]["effects"]["copy"]["configuration"]["scale"] = 42
    assert analyze(candidate)["observations"] == []


def test_proposal_requires_named_buffer_identity():
    expert = _lift([_event(0, load=True), _event(1, read=True), _event(2, read=True)])
    del expert["program"]["buffers"]
    result = compare(_candidate(), expert)
    assert result["expert"]["observations"]
    assert not result["opportunities"]
    hint, = result["compiler_hints"]
    assert hint["family"] == "resident_operand" and hint["expert_loads"] == [0]
    assert hint["candidate_kind"] == "repeated_copy"
    expert["target"]["effect_identity"]["facts_sha256"] = "different"
    assert compare(_candidate(), expert)["compiler_hints"] == []


def test_effect_profile_counts_atlas_style_local_invalidation_only_as_local():
    transfer = _event(0, load=True)
    transfer["reads"] = {"ranges": [[128, 144]]}
    transfer["memory"] = {"ranges": [[8, 24]]}  # Scalar VMEM invalidation on DMA load.
    store = _event(1, read=True)
    store["memory"] = {"ranges": [[128, 144]]}
    store["effects"]["host_writes"] = {"ranges": [[128, 144]]}
    result = analyze(_lift([transfer, store]))["effect_profile"]["host_footprints"]
    read = result["read"]["by_buffer"]["weight"]
    assert read == result["write"]["by_buffer"]["weight"]
    assert (read["requests"], read["footprint_bytes"], read["unique_bytes"], read["repeated_footprint_bytes"]) == (
        1, 16, 16, 0,
    )
    assert result["write"]["unattributed_bytes"] == 0


def test_operand_refetch_uses_equal_typed_workloads_and_logical_coverage():
    contract = {"operation": "matmul", "tensors": [
        {"name": "weight", "shape": [4, 4], "dtype": "i8", "access": "read"},
        {"name": "rhs", "shape": [4, 4], "dtype": "i8", "access": "read"},
        {"name": "output", "shape": [4, 4], "dtype": "i32", "access": "write"},
    ], "readout": "full"}
    loads = [_event(0, load=True), _event(1, load=True)]
    for event in loads:
        event["reads"] = {"ranges": [[128, 144]]}
    candidate = analyze(_lift(loads)) | {"compiler": {"contract": contract}}
    expert = analyze(_lift(loads[:1])) | {"catalog_contract": contract}
    gap, = compare_observations(candidate, expert)["extra_operand_reads"]
    assert gap["extra_footprint_bytes"] == gap["unique_bytes"] == 16
    assert gap["candidate"]["repeated_interval"] == {"range": [0, 16], "requests": [0, 1]}

    expert["effect_profile"]["host_footprints"]["read"]["by_buffer"]["weight"]["unique_ranges_sha256"] = "other"
    assert compare_observations(candidate, expert)["extra_operand_reads"] == []
    expert["catalog_contract"] = {**contract, "readout": {"scale_bits": 1073741824, "relu": False}}
    assert compare_observations(candidate, expert)["contract_comparison"] == "different_workload_contracts"


def test_reads_precomputed_analysis_as_expert(tmp_path):
    expert = _lift([_event(0, load=True), _event(1, read=True), _event(2, read=True)])
    candidate_dir, expert_dir = tmp_path / "candidate", tmp_path / "expert"
    candidate_dir.mkdir()
    expert_dir.mkdir()
    (candidate_dir / "lifted.json").write_text(json.dumps(_candidate()))
    (expert_dir / "lifted.json").write_text(json.dumps(expert))
    api.analyze(expert_dir, expert_dir)
    raw = api.analyze(candidate_dir, tmp_path / "raw", expert=expert_dir)
    prepared = api.analyze(candidate_dir, tmp_path / "cached", expert=expert_dir / "analysis.json")
    assert prepared["opportunities"] == raw["opportunities"]
    assert len(prepared["opportunities"]) == 1


def test_catalog_resolves_only_the_bound_digest_and_refuses_escape(tmp_path):
    expert = _lift([_event(0, load=True), _event(1, read=True), _event(2, read=True)])
    candidate_dir, expert_dir = tmp_path / "candidate", tmp_path / "expert"
    candidate_dir.mkdir()
    expert_dir.mkdir()
    (candidate_dir / "lifted.json").write_text(json.dumps(_candidate()))
    (expert_dir / "lifted.json").write_text(json.dumps(expert))
    api.analyze(expert_dir, expert_dir)
    prepared = expert_dir / "analysis.json"
    catalog = tmp_path / "experts.json"
    row = {"analysis": "expert/analysis.json", "analysis_sha256": file_sha256(prepared),
           "program_sha256": "example", "scope": "sample"}
    doc = {"schema": "merlin.cca_expert_catalog", "experts": {"known": row}}
    catalog.write_text(json.dumps(doc))
    result = api.analyze(candidate_dir, tmp_path / "checked", expert_catalog=catalog, expert_id="known")
    assert result["selected_expert"] == {"id": "known", **row}
    assert result["opportunities"]
    with pytest.raises(ValueError, match="unknown or malformed CCA expert"):
        api.analyze(candidate_dir, tmp_path / "unknown", expert_catalog=catalog, expert_id="../known")
    row["analysis"] = "expert/../expert/analysis.json"
    catalog.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="relative to its catalog"):
        api.analyze(candidate_dir, tmp_path / "outside", expert_catalog=catalog, expert_id="known")
    row["analysis"] = "expert/analysis.json"
    row["analysis_sha256"] = "bad"
    catalog.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="digest differs"):
        api.analyze(candidate_dir, tmp_path / "bad", expert_catalog=catalog, expert_id="known")


def _strided_load(seq, address, row, *, blocks=1, stride=16):
    result = _event(seq, load=True, address=address, row=row)
    effects = result["effects"]
    region = effects["local_writes"][0]
    effects["local_writes"] = [region | {"rows": [row + 8 * i, row + 8 * i + 4]} for i in range(blocks)]
    effects["copy"]["host_ranges"] = [[address + stride * i, address + stride * i + 4 * blocks] for i in range(4)]
    result["reads"] = {"regions": [{"address": address, "rows": 4, "row_stride": stride, "row_bytes": 4 * blocks}]}
    return result


@pytest.mark.parametrize(("gap", "stride", "local_row", "should_match"), [
    (4, 16, 24, True), (5, 16, 24, False), (4, 12, 24, False), (4, 16, 25, False),
])
def test_command_grouping_respects_exact_host_ranges_and_local_destinations(gap, stride, local_row, should_match):
    candidate = _lift([_strided_load(0, 128, 16),
                       _strided_load(1, 128 + gap, local_row, stride=stride),
                       _event(2, read=True, row=16), _event(3, read=True, row=local_row)])
    expert = _lift([_strided_load(0, 1024, 40, blocks=4),
                    _event(1, read=True, row=40), _event(2, read=True, row=48)], address=1024)
    for lifted in (candidate, expert):
        lifted["program"]["buffers"]["weight"]["bytes"] = 64
    proposals = [row for row in compare(candidate, expert)["opportunities"] if row["kind"] == "group_transfers"]
    assert bool(proposals) == should_match
    if proposals:
        assert proposals[0]["requested_bytes"] == 32
        assert proposals[0]["logical_ranges"] == tuple(("weight", lo, lo + 8) for lo in (0, 16, 32, 48))


@pytest.mark.parametrize("second_read", ["whole", "split", "tail", "masked", "other_block", "overwritten", "hole_in_host", "candidate_tail"])
def test_grouped_sections_only_credit_consumers_of_the_selected_panel(second_read):
    left = _strided_load(0, 128, 16)
    right = _strided_load(1, 132, 24)
    # The final block of a real transfer can be narrower than one full block.
    right["effects"]["local_writes"][0]["columns"] = 2
    right["effects"]["copy"]["host_ranges"] = [[132 + 16 * row, 134 + 16 * row] for row in range(4)]
    right["reads"]["regions"][0]["row_bytes"] = 2
    right_consumer = _event(3, read=True, row=24)
    right_consumer["effects"]["local_reads"][0]["columns"] = 2
    if second_read == "candidate_tail":
        right_consumer["effects"]["local_reads"][0]["rows"] = [24, 26]
    candidate = _lift([left, right, _event(2, read=True, row=16), right_consumer])

    wide = _strided_load(0, 1024, 40, blocks=3)
    # Compare the last two blocks (4 and 2 columns) of a three-block transfer.
    wide["effects"]["local_writes"][-1]["columns"] = 2
    wide["effects"]["copy"]["host_ranges"] = [[1024 + 16 * row, 1034 + 16 * row] for row in range(4)]
    wide["reads"]["regions"][0]["row_bytes"] = 10
    before = _event(1, read=True, row=40)
    first = _event(2, read=True, row=48)
    last = _event(3, read=True, row=56)
    access, = last["effects"]["local_reads"]
    access["columns"] = 2
    events = [wide, before, first, last]
    if second_read == "split":
        access["rows"] = [56, 58]
        upper = _event(4, read=True, row=58)
        upper["effects"]["local_reads"][0].update(columns=2, rows=[58, 60])
        events.append(upper)
    elif second_read == "tail":
        access["rows"] = [56, 58]
    elif second_read == "masked":
        access["columns"] = 1
    elif second_read == "other_block":
        access.update(columns=4, rows=[40, 44])
    elif second_read == "overwritten":
        overwrite = _event(3, load=True, row=56)
        last.update(seq=4, pc=16)
        events.insert(3, overwrite)
    elif second_read == "hole_in_host":
        wide["effects"]["copy"]["host_ranges"].pop()
    # Different host bases are equivalent only through the named-buffer ranges.
    expert = _lift(events, address=1028)
    for lifted in (candidate, expert):
        lifted["program"]["buffers"]["weight"]["bytes"] = 80

    result = compare(candidate, expert)
    proposals = [p for p in result["opportunities"] if p["kind"] == "group_transfers"]
    if second_read not in ("whole", "split"):
        assert not proposals
        return
    proposal, = proposals
    assert proposal["requested_bytes"] == 24
    assert proposal["logical_ranges"] == tuple(("weight", row, row + 6) for row in (0, 16, 32, 48))
    subsection = next(row for row in result["expert"]["observations"]
                      if row["kind"] == "multi_block_subsection" and row["logical_ranges"] == proposal["logical_ranges"])
    assert subsection["consumers"] == ([2, 3] if second_read == "whole" else [2, 3, 4])
    assert 1 not in subsection["consumers"]

    # Old persisted expert rows remain useful as broad hints, but cannot attest panel consumption.
    for row in result["expert"]["observations"]:
        row.pop("block_consumption", None)
    hints = compare_observations(result["candidate"], result["expert"])
    assert not hints["opportunities"]
    assert any(row["family"] == "grouped_transfer" for row in hints["compiler_hints"])


def test_sliding_reload_has_exact_overlapping_rows_and_refuses_opaque_writer():
    candidate = _lift([_strided_load(0, 128, 16), _event(1, read=True),
                       _event(2), _strided_load(3, 144, 16), _event(4, read=True)])
    candidate["program"]["buffers"]["weight"]["bytes"] = 80
    before = {row["kind"]: row for row in analyze(candidate)["observations"]}
    report = before["sliding_window_reload"]
    assert report["shared_host_ranges"] == [[144, 148], [160, 164], [176, 180]]
    candidate["events"][2]["effects"] = {"unknown": "unmodeled store"}
    assert not analyze(candidate)["observations"]


def test_staging_stays_a_hypothesis_until_compiler_proves_matching_consumers():
    candidate = _lift([_strided_load(0, 128, 16), _event(1, read=True),
                       _strided_load(2, 144, 16), _event(3, read=True)])
    candidate["program"]["buffers"]["weight"]["bytes"] = 96
    expert = _lift([_strided_load(0, 1024, 40), _event(1, read=True, row=40),
                    _strided_load(2, 1040, 64), _event(3, read=True, row=64),
                    _strided_load(4, 1056, 88), _event(5, read=True, row=88)], address=1024)
    expert["program"]["buffers"]["weight"]["bytes"] = 96
    result = compare(candidate, expert)
    [hypothesis] = result["opportunities"]
    assert hypothesis["kind"] == "inspect_rolling_window"
    assert hypothesis["status"] == "hypothesis"


@pytest.mark.parametrize("wait_channel", [2, 3])
def test_async_copy_needs_its_own_wait_before_a_consumer(wait_channel):
    issued = _event(0, load=True)
    issued["effects"]["issues"] = 2
    waited = _event(2)
    waited["effects"]["completes"] = wait_channel
    candidate = _lift([issued, _event(1, read=True, row=32), waited, _event(3, read=True)])
    observations = analyze(candidate)["observations"]
    if wait_channel == 2:
        report, = observations
        assert report["kind"] == "completed_transfer"
        assert report["loads"] == [0] and report["completion_events"] == [2] and report["consumers"] == [3]
    else:
        assert not observations


@pytest.mark.parametrize("clobber", [False, True])
def test_late_wait_cannot_qualify_a_copy_with_an_early_conflict(clobber):
    issued = _event(0, load=True)
    issued["effects"]["issues"] = 2
    conflict = _event(1, read=not clobber)
    if clobber:
        conflict["effects"]["local_writes"] = [{"memory": "banked", "rows": [18, 19], "columns": 1}]
    waited = _event(2)
    waited["effects"]["completes"] = 2
    candidate = _lift([issued, conflict, waited, _event(3, read=True), _event(4, read=True)])

    result = analyze(candidate)
    assert not result["observations"]
    assert result["barriers"] == [{"event": 1, "pc": 4, "producer": 0, "channel": 2,
                                   "reason": f"local {'overwrite' if clobber else 'read'} before transfer completion"}]


def test_new_copy_cannot_reuse_rows_of_a_pending_transfer():
    issued = _event(0, load=True)
    issued["effects"]["issues"] = 2
    waited = _event(3)
    waited["effects"]["completes"] = 2
    candidate = _lift([issued, _event(1, read=True), _event(2, load=True), waited,
                       _event(4, read=True), _event(5, read=True)])
    result = analyze(candidate)
    assert not result["observations"]
    assert [item["reason"] for item in result["barriers"]] == [
        "local read before transfer completion", "local overwrite before transfer completion",
    ]


def test_lifted_hardware_loop_is_reported_without_inventing_internal_retirement():
    lifted = _lift([])
    lifted["hardware_loops"] = [{
        "event": 3, "pc": 16, "command": "LOOP", "slot": 1, "configured_by": {"CONFIG": 8}, "shape": {"K": 4},
        "flags": {"reuse": 1}, "unknown": {"A": "not configured"}, "unrolls_to": {"MOVE": None, "COMPUTE": 4},
        "derived_from": "example-hardware.scala",
    }]
    result = analyze(lifted)
    assert not result["observations"]
    operation, = result["hardware_loop_launches"]
    assert operation["unknown"] == {"A": "not configured"}
    assert operation["unrolls_to"] == {"MOVE": None, "COMPUTE": 4}


def test_rolling_hint_shows_observed_overlap_and_short_tail_instead_of_disjoint_staging():
    def stream(out, first, local, stride, rows, count=3):
        for n in range(count):
            seq, offset = len(out), first + stride * n
            start = local + 8 * n
            load = _strided_load(seq, offset, start)
            load["effects"]["local_writes"][0]["rows"] = [start, start + rows]
            load["effects"]["copy"]["host_ranges"] = [[offset + 16 * i, offset + 16 * i + 4] for i in range(rows)]
            load["reads"]["regions"][0]["rows"] = rows
            consume = _event(seq + 1, read=True, row=start)
            consume["effects"]["local_reads"][0]["rows"] = [start, start + rows]
            out.extend((load, consume))

    events = []
    stream(events, 1024, 40, 64, 4)
    stream(events, 2048, 80, 16, 4)
    stream(events, 2272, 120, 16, 2)
    expert = _lift(events, address=1024)
    expert["program"]["buffers"] = {"other": {"address": 1024, "bytes": 192},
                                      "source": {"address": 2048, "bytes": 384}}
    for site in expert["sites"]:
        seq = site["pc"] // 4
        site["loops"] = [seq // 6]
    result = compare(_lift([]), expert)
    assert not result["opportunities"]
    hint, = (row for row in result["compiler_hints"] if row["family"] == "rolling_window")
    assert hint["expert_loads"] == [6, 8] and hint["candidate_kind"] is None
    assert [(e["buffer"], e["rows"], e["overlap_rows"], e["consumers"]) for e in hint["examples"]] == [
        ("source", [4, 4], 3, [7, 9]), ("source", [2, 2], 1, [13, 15]),
    ]
    assert hint["examples"][0]["first_overlapping_row"] == (16, 20)
    assert hint["examples"][0]["last_overlapping_row"] == (48, 52)

    for row in result["expert"]["observations"]:
        if row["kind"] == "spatial_staging":
            row["shared_logical_ranges"] = []
    no_overlap = compare_observations(result["candidate"], result["expert"])
    assert all(row["family"] != "rolling_window" for row in no_overlap["compiler_hints"])


def test_cca_analysis_stdout_stays_bounded_when_evidence_is_large(monkeypatch, capsys, tmp_path):
    from argparse import Namespace

    from merlin.tools.cca.cli import _analyze

    opportunities = [{"kind": "reuse_operand", "status": "proposal", "candidate_loads": [1, 2], "expert_loads": [3]}] * 4000
    def analyze(*args, **kwargs):
        return {"opportunities": opportunities}, {"citations": {}}
    monkeypatch.setattr(api, "analyze_with_citations", analyze)
    assert _analyze(Namespace(candidate=tmp_path, out=tmp_path, expert=None, expert_catalog=None, expert_id=None)) == 0
    output = capsys.readouterr().out
    assert output.count("reuse_operand") == 5
    assert "3995 more opportunities recorded in analysis.json" in output and len(output) < 1000


def test_broker_citation_binds_the_observation_to_exact_consumed_bytes(tmp_path):
    from merlin.agent.nodes.tools import TOOLS
    from merlin.agent.nodes.tools.broker import Broker
    from merlin.common.disk import compress
    from merlin.tools.cca.citations import verify

    candidate = tmp_path / "workspace/candidate"
    candidate.mkdir(parents=True)
    given = candidate / "lifted.json"
    given.write_text(json.dumps(_candidate()))
    catalog_path = tmp_path / "private-catalog/catalog.json"
    catalog_path.parent.mkdir()
    lift = catalog_path.parent / "lift"
    lift.mkdir()
    expert = _lift([_event(0, load=True), _event(1, read=True), _event(2, read=True)])
    (lift / "lifted.json").write_text(json.dumps(expert))
    api.analyze(lift, lift)
    expert_analysis = lift / "analysis.json"
    catalog_path.write_text(json.dumps({
        "schema": "merlin.cca_expert_catalog",
        "experts": {"source": {"analysis": "lift/analysis.json", "analysis_sha256": file_sha256(expert_analysis),
                               "program_sha256": "example", "scope": "test scope"}},
    }))
    log = tmp_path / "trusted-log.jsonl"
    broker = Broker([TOOLS["cca"]], candidate.parent, [catalog_path.parent], log,
                    {"cca": {"expert_catalog": catalog_path}})
    listing = broker.handle({"id": 1, "method": "tools/list"})["result"]["tools"]
    assert str(catalog_path.parent) not in json.dumps(listing)
    schemas = {tool["name"]: tool["inputSchema"] for tool in listing}
    for name in ("cca_analyze", "cca_query", "cca_schedule"):
        assert schemas[name]["properties"]["expert_id"]["enum"] == ["source"]
        assert ("expert_id" in schemas[name]["required"]) == (name != "cca_schedule")
        assert {"expert", "expert_catalog"}.isdisjoint(schemas[name]["properties"])
    parameters = {"candidate": "candidate", "out": "output", "expert_id": "source"}
    text, error = broker.call("cca_analyze", parameters)
    assert not error and str(catalog_path) not in text
    citation, = [line.split()[-1] for line in text.splitlines() if line.startswith("CCA citation resident_operand")]
    report = candidate.parent / "output/analysis.json"
    index = json.loads((report.parent / "opportunities.json").read_bytes())
    assert index["analysis_sha256"] == file_sha256(report)
    item, = [r for r in index["observations"] if r["citation"] == citation]
    assert item["scope"] == "hypothesis"
    assert item["routes"][0]["admission"] == "unchecked"
    assert item["candidate_rewrite"]["timing"] == "unmeasured"
    receipt = verify(report, log, citation)
    assert receipt["expert_catalog_bound"] is True
    assert receipt["family"] == "resident_operand"
    assert receipt["observation"]["expert_loads"] == [0]
    assert receipt["analysis_sha256"] == file_sha256(report)
    assert receipt["inputs"] == {
        "candidate_lift_sha256": file_sha256(given),
        "expert": {"kind": "catalog", "id": "source", "catalog_sha256": file_sha256(catalog_path),
                   "analysis_sha256": file_sha256(expert_analysis)},
    }
    assert broker.call("cca_analyze", {**parameters, "expert_id": "unavailable"})[1] is True
    assert broker.call("cca_analyze", {**parameters, "expert": "other"})[1] is True
    assert "missing required argument 'commands'" in broker.call("cca_schedule", {})[0]
    assert "supplied by the run" in broker.call("cca_schedule", {"expert_catalog": "other"})[0]
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert calls[0]["evidence"]["citations"][citation]["analysis_sha256"] == file_sha256(report)
    assert "evidence" not in calls[-1]

    with pytest.raises(ValueError, match="does not match"):
        verify(report, log, "0" * 64)
    given.write_text(given.read_text() + "\n")
    changed, error = broker.call("cca_analyze", {**parameters, "out": "reformatted"})
    assert not error
    assert citation not in changed
    with pytest.raises(ValueError, match="does not match"):
        verify(candidate.parent / "reformatted/analysis.json", log, citation)

    archived, *_ = compress(log)
    assert verify(report, archived, citation) == receipt
    assert verify(report, log, citation) == receipt
    log.write_text(json.dumps({**calls[0], "error": True}) + "\n")
    with pytest.raises(ValueError, match="absent"):
        verify(report, log, citation)
    report.write_text(report.read_text() + "\n")
    with pytest.raises(ValueError, match="does not match"):
        verify(report, log, citation)


def test_cross_target_relation_produces_only_a_hypothesis(tmp_path):
    candidate = _candidate()
    expert = _lift([_event(0, load=True), _event(1, read=True), _event(2, read=True)])
    for body, spec in ((candidate, "a"), (expert, "b")):
        body["target"] = {
            "spec": {"sha256": spec * 64},
            "effect_identity": {"binding_sha256": "c" * 64, "facts_sha256": "d" * 64},
        }

    def save(body, name):
        path = tmp_path / name
        path.mkdir()
        (path / "lifted.json").write_text(json.dumps(body))
        return path

    left, right = save(candidate, "target"), save(expert, "source")
    assert not api.analyze(left, tmp_path / "local", expert=right)["compiler_hints"]
    result = api.analyze(left, tmp_path / "transfer", expert=right, transfer=True)
    hint, = result["compiler_hints"]
    assert hint["status"] == "cross_target_hypothesis"
    assert hint["candidate_witness"]["loads"] == [0, 3]
    assert hint["candidate_witness"]["dataflow"]["reads"] == [
        {"producer": 0, "consumer": 1}, {"producer": 3, "consumer": 4},
    ]
    assert hint["expert_witness"]["consumers"] == [1, 2]
    assert hint["expert_witness"]["dataflow"] == {
        "source_intervals": (("weight", 0, 16),), "copies": [0], "visibility": [],
        "reads": [{"producer": 0, "consumer": 1}, {"producer": 0, "consumer": 2}],
    }
    assert not result["opportunities"]
    candidate["events"][2]["effects"]["local_writes"] = [{"memory": "banked", "rows": [16, 20]}]
    (left / "lifted.json").write_text(json.dumps(candidate))
    assert not api.analyze(left, tmp_path / "clobber", expert=right, transfer=True)["compiler_hints"]


def test_pending_store_protects_local_source_until_its_own_wait():
    drain = _event(0, read=True)
    drain["effects"]["issues"] = 1
    other = _event(1)
    other["effects"]["completes"] = 0
    wait = _event(4)
    wait["effects"]["completes"] = 1
    events = [drain, other, _event(2, load=True, row=20), _event(3, load=True, row=19)]
    result = analyze(_lift(events))
    assert result["transfer_history"]["pending_stores"] == [0]
    assert result["barriers"] == [{"event": 3, "pc": 12, "reader": 0, "channel": 1,
                                  "reason": "local overwrite before outgoing transfer completion"}]
    result = analyze(_lift([*events, wait, _event(5, load=True)]))
    assert not result["transfer_history"]["pending_stores"]
    assert len(result["barriers"]) == 1


def test_completed_transfer_can_be_replaced_before_any_consumer_reads_it():
    left = _event(0, load=True)
    right = _event(2, load=True, address=256)
    wait, again = _event(1), _event(3)
    left["effects"]["issues"] = right["effects"]["issues"] = 1
    wait["effects"]["completes"] = again["effects"]["completes"] = 1
    result = analyze(_lift([left, wait, right, again, _event(4, read=True), _event(5, read=True)]))
    assert not result["barriers"]
    first, second = result["transfer_history"]["loads"]
    assert first["overwritten_before_bound_read"] == 2
    assert first["completion"] == 1 and not first["consumers"]
    assert second["completion"] == 3 and second["consumers"] == [4, 5]
