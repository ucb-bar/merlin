"""Check semantic constraints without selecting an accelerator schedule."""

from copy import deepcopy

import pytest

from merlin.contracts import load_design
from merlin.oot.engines.base import MARKER, read_result
from merlin.testgen.qualification.controller_order import compare_launches
from merlin.testgen.qualification.interleaving import reconcile
from merlin.testgen.qualification.resources import describe
from merlin.testgen.workload.section_replay import _connected_inputs
from merlin.verification.command_stream import Abstained, Machine, Refuted
from tests.unit.contracts.test_command_probes import mover, spec_test


def test_capacity_is_not_observed_overlap():
    other = mover()
    transfers = other.software["transfers"]["copy"]
    assert describe(other)["transfers"]["copy"]["channels"] is None
    transfers["channels"] = 3
    assert describe(other)["transfers"]["copy"]["channels"] == 3
    assert describe(other)["observed_overlap"] == "unmeasured"
    limits = describe(load_design("examples/designs/atlas/spec"))
    assert limits["transfers"]["dma"]["channels"] == 8
    assert limits["products"]["mxu0_matmul"]["timing"]["read_ports"] == 2


def test_queue_balance_with_concurrent_service_and_issue():
    samples = [
        [3, 0, 0, 1, 1, 1, 0, 0],
        [4, 0, 0, 1, 0, 1, 1, 0],
        [5, 0, 0, 1, 1, 1, 1, 0],
        [6, 0, 0, 1, 1, 1, 1, 1],
        [7, 0, 0, 0, 1, 1, 0, 1],
        [8, 0, 0, 0, 1, 0, 0, 0],
    ]
    events = [dict(tick=t, command=k) for t, k in [(3, "fill"), (5, "work"), (6, "work")]]
    credits = [dict(tick=t, port=p, occupancy=1) for t, p in [(6, "a"), (6, "b"), (7, "b")]]
    result = reconcile(samples, ["a", "b"], events, credits)
    assert result["overlapping_queue_ticks"] == result["output_blocked_ticks"] == 1
    for changed in (credits[:-1], credits + credits[:1], [credits[0] | {"tick": 3}, *credits[1:]]):
        with pytest.raises(ValueError):
            reconcile(samples, ["a", "b"], events, changed)


def test_product_order_across_launches():
    one = dict(commands=["push", "first", "reuse"], groups=1, uses=1)
    two = one | dict(uses=2)
    stream = [dict(tick=i, command=k) for i, k in enumerate("push first push first copy push reuse".split())]
    assert compare_launches([one, two], stream)["checked"] == 6
    with pytest.raises(ValueError):
        compare_launches([two, one], stream)


def test_order_distinguishes_equal_totals_and_different_reuse():
    from merlin.contracts.isa.visits import Visits
    from merlin.testgen.qualification.controller_order import compare

    expected = Visits(((2, 1, 3), (3, 1, 0))).sequence(("set", "first", "again"))
    assert expected["groups"] == 4 and expected["products"] == 8 and "uses" not in expected
    stream = [dict(command=name, tick=i) for i, name in enumerate(
        "set first set first set first set again set again set first set again set again".split())]
    assert compare(expected, stream)["checked"] == 16
    for wrong in (Visits(((2, 3, 1), (3, 1, 0))), Visits(((4, 2),))):
        with pytest.raises(ValueError, match="expected again"):
            compare(wrong.sequence(("set", "first", "again")), stream)


def test_relative_guard_and_invalid_axis_block_count_inference():
    from merlin.contracts.isa.command_binding import HardwareLoop
    from merlin.contracts.isa.effect_expression import Expr
    from merlin.contracts.isa.execution import loop_operation

    counts = (("set", 4), ("first", 2), ("again", 2))
    loop = HardwareLoop("send", (), 1, (), product_order=("set", "first", "again"),
                        unrolls_when=Expr("flag == 1", {"flag"}), visit_axes=(("length", "a", "b"),),
                        unrolls_to=tuple((k, Expr(n, set())) for k, n in counts))

    def launch(b, relative):
        env = {"flag": 1, "length": 2, "a": 1, "b": b}
        return loop_operation(loop, 0, 0, 0, 0, {"pcs": {}}, env, relative, {}, None, None)

    assert launch(3, set())["product_sequence"]["visit_axes"] == [[2, 1, 3]]
    assert "product_sequence" in launch(2, set())["unknown"]
    for blocked in (launch(-1, set()), launch(3, {"flag"}), launch(3, {"b"})):
        assert "unrolls_to" in blocked["unknown"]
        assert set(blocked["unrolls_to"].values()) == {None}


def test_pending_and_active_bank_cannot_be_reused():
    machine = Machine(load_design("examples/designs/mx_gemmini/spec"))
    load = "MX_LOAD_SCALES.mx_load_scales"
    config = "CONFIG_SCALE_MEM.config_scale_mem"
    request = dict(select=1, destination=0, dram=256, pitch=16, rows=1, row_bytes=16, gated=1)
    fields = dict(managed=1, act_in_place=1, act_half=0, weight_half=0, lut_log2_rows=1,
                  weight_codebooks_in_half=0, act_codebooks_in_half=0)
    machine.begin_plane(0, load, request)
    with pytest.raises(Abstained, match="completion"):
        machine.issue(1, config, fields)
    assert not machine.planes
    machine.complete_plane(0)
    with pytest.raises(Refuted, match="unknown transfer"):
        machine.complete_plane(0)
    machine.issue(2, config, fields)
    with pytest.raises(Abstained, match="release"):
        machine.begin_plane(3, load, request)
    machine.begin_plane(4, load, request | {"destination": 4096})
    machine.complete_plane(4)
    machine.issue(5, config, fields | dict(weight_half=1))
    # Changing the selected bank does not prove all prior readers drained.
    with pytest.raises(Abstained, match="release"):
        machine.begin_plane(6, load, request)
    machine.release_plane("weight_scales", 0)
    with pytest.raises(Refuted, match="active plane"):
        machine.release_plane("weight_scales", 0)
    with pytest.raises(Abstained, match="release"):
        machine.begin_plane(6, load, request | {"destination": 4096})
    machine.begin_plane(6, load, request)
    with pytest.raises(Refuted, match="crosses"):
        machine.begin_plane(7, load, request | dict(destination=4088))


def test_output_dependency_belongs_to_selected_result():
    gen = spec_test.generator(mover(split=True), 0)
    isa = gen.isa
    case, = isa.forms["SPLIT.split_copy"]["cases"]
    for name in ("hidden", "other", "local"):
        isa.stores[name] = dict(isa.stores["local"], registers=1)
    case["reads"][0]["memory"] = "hidden"
    case["writes"][0]["memory"] = "other"
    # Only the second output reaches host. It depends on a different input.
    with pytest.raises(Abstained, match="no described consumer"):
        gen.consumer_path("FETCH.fetch", "hidden")
    case["reads"][1] = deepcopy(case["reads"][0])
    path = gen.consumer_path("FETCH.fetch", "hidden")
    assert len(path) == 1 and path[0][-1] == 1


def test_connected_phase_checks_every_port():
    replayed = [dict(index=0), dict(index=1)]
    graph = dict(sections=[dict(index=i, inputs=1, outputs=1) for i in range(2)],
                 edges=[dict(producer=dict(argument=0), consumers=[dict(section=0, port=0)], returns=[]),
                        dict(producer=dict(section=0, port=0), consumers=[dict(section=1, port=0)], returns=[]),
                        dict(producer=dict(section=1, port=0), consumers=[], returns=[0])])
    assert _connected_inputs(graph, replayed, 1, 1)[1][0]["section"] == 0
    for rows in ([], replayed[:1], replayed[::-1]):
        with pytest.raises(ValueError):
            _connected_inputs(graph, rows, 1, 1)
    for edges in (graph["edges"][1:], graph["edges"] * 2):
        with pytest.raises(ValueError):
            _connected_inputs(graph | dict(edges=edges), replayed, 1, 1)


def test_failure_marker_overrides_success():
    log = f"{MARKER} cycles=3 mismatches=0\nresource stalled"
    assert read_result(log, 0)[0]
    assert read_result(log, 0, failure_markers=["resource stalled"])[:2] == (False, None)


def test_mapped_phases_must_cover_the_declared_order():
    from types import SimpleNamespace
    from merlin.testgen.workload.applications import declared_capture

    design = mover()
    design.application["workloads"].append(dict(id="two", phases=["pack", "apply"]))
    bundle = SimpleNamespace(workload="two", programs=[SimpleNamespace(name="body", results=[0, 1])])
    phases = [dict(phase=name, program="body", results=[i]) for i, name in enumerate(("pack", "apply"))]
    assert declared_capture(design, bundle, phase_outputs=phases)["phase_outputs"] == phases
    with pytest.raises(ValueError):
        declared_capture(design, bundle, phase_outputs=phases[::-1])


def test_register_binding_requires_actual_storage_evidence():
    from types import SimpleNamespace
    from merlin.contracts.isa.command_effects import command_effects
    from merlin.contracts.isa.effect_memory import LocalMemory

    name = "TRANSFER"
    domain = dict(offset=4, width=1, unit="pair")
    operand = dict(register_file="pair", domain=domain, offset=4, width=1, field="dest", span=1, access="write")
    layouts = {name: SimpleNamespace(register_operands=[operand], registers={}, fields=[])}
    rules = {name: dict(register_files=dict(pair=dict(memory="array", rows="8")))}

    def bind(storage, missing=None):
        return command_effects(rules, None, layouts, set(), {}, {}, {"array": storage},
                               operand_slices={(4, 1): "operand"}, spec_constants={}, missing_storage=missing)[name]

    partial = bind(None)
    assert partial.scope == "operand_only" and partial.unmodeled_register_files == ("pair",)
    assert partial.missing_storage_facts == ()  # no basis to attribute this to the extraction
    reported = bind(None, {"array": ("bank.a", "bank.b"), "other": ("bank.c",)})
    event = reported.evaluate({"dest": 1}, {}, None, None)
    assert event["missing_storage_facts"] == ["bank.a", "bank.b"]
    assert event["scope"] == "operand_only" and event["local_writes"] == []
    full = bind(LocalMemory("array", 16, 1, 16, 16, 8, "fact"))
    assert full.scope is None and full.writes[0].evaluate({"dest": 1}, ())[0]["rows"] == [8, 16]


def test_passthrough_requires_original_host_payload():
    samples = [[3, 0, 0, 1, 1, 1, 0], [4, 0, 1, 0, 1, 0, 0]]
    host = dict(name="set", form="select", operands={"addr": {"value": 1}})
    event = dict(tick=3, command="set", role="config", form="select", operands={"addr": 1})
    assert reconcile(samples, ["a"], [event], [], prefix=[host])["passthrough"] == 1
    with pytest.raises(ValueError, match="passthrough"):
        reconcile(samples, ["a"], [event | {"operands": {"addr": 2}}], [], prefix=[host])


def test_dma_reconciliation_requires_the_same_bytes_and_reports_unknowns():
    from merlin.testgen.qualification.controller_order import _dma

    launches = [{"reads": {"ranges": [[4, 12]]}, "writes": {"ranges": []}}]
    events = [{"reads": {"ranges": [[4, 9], [7, 10]]}, "effects": {}},
              {"reads": {"ranges": [[10, 12]]}, "effects": {}}]
    result = _dma(launches, events)
    assert result["reads"]["bytes"] == 8 and result["writes"]["bytes"] == 0
    events[0].update(role="load", effects={"copy_unknown": "unmodeled local replication"})
    assert _dma(launches, events) == result
    mixed = dict(events[0], writes={"ranges": []})
    assert _dma(launches, [mixed])["reads"]["status"] == "unresolved"
    barrier = {"effects": {"unknown": "unmodeled command"}}
    assert _dma(launches, [*events, barrier])["writes"]["status"] == "unresolved"
    events[1]["reads"]["ranges"] = [[10, 11], [12, 13]]
    with pytest.raises(ValueError, match="byte footprint"):
        _dma(launches, events)
    events[1]["reads"]["unbounded"] = "unknown address"
    assert _dma(launches, events)["reads"]["status"] == "unresolved"


def test_service_controls_may_change_arbitration_but_not_per_queue_payloads():
    from merlin.testgen.qualification.interleaving import compare_service

    def replay(order, period, value=2):
        events = [dict(tick=3+i, command=name, operands={"row": value if name == "work" else 9})
                  for i, name in enumerate(order)]
        samples = [[3, 0, 0, 1, 1, 1, 0, 0], [4, 0, 0, 1, 1, 1, int(order[0] == "fill"), int(order[0] == "work")],
                   [5, 0, 0, 0, 1, 1, 1, 1], [6, 0, 0, 0, 1, 0, 0, 0]]
        credits = [dict(tick=5, port=p, occupancy=1) for p in ("a", "b")]
        queues = reconcile(samples, ["a", "b"], events, credits)
        return dict(queues=queues, module="sequencer", design_sha256="d", input_sha256="i",
                    source_sha256="s", service={"period": period})

    first, next_run = replay(["fill", "work"], 1), replay(["work", "fill"], 2)
    assert compare_service(first, next_run)["order_changed"]
    with pytest.raises(ValueError, match="payload sequence.*b"):
        compare_service(first, replay(["work", "fill"], 2, value=3))
    with pytest.raises(ValueError, match="distinct"):
        compare_service(first, first)
    with pytest.raises(ValueError, match="input words"):
        compare_service(first, next_run | {"input_sha256": "other"})


def test_resident_operand_keeps_its_bank_without_a_load():
    machine = Machine(load_design("examples/designs/mx_gemmini/spec"))
    load = "MX_LOAD_SCALES.mx_load_scales"
    config = "CONFIG_SCALE_MEM.config_scale_mem"
    request = {"select": 1, "destination": 0, "dram": 256, "pitch": 16, "rows": 1, "row_bytes": 16, "gated": 1}
    settings = {"managed": 1, "act_in_place": 1, "act_half": 0, "weight_half": 0, "lut_log2_rows": 1,
                "weight_codebooks_in_half": 0, "act_codebooks_in_half": 0}
    machine.begin_plane(1, load, request)
    machine.complete_plane(1)
    machine.issue(2, config, settings)
    with pytest.raises(Abstained, match="release"):
        machine.begin_plane(3, load, request | {"select": 0})
    machine.begin_plane(4, load, request | {"select": 0, "destination": 4096})
