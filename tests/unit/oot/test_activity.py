"""Model service, actor occupancy and placement have different denominators."""

import csv
import json

import pytest

from merlin.agent.activity import export
from merlin.common.digest import sha256_file
from merlin.oot.engines.drivers.activity import analyze, feedback


@pytest.fixture
def sample(tmp_path):
    model = tmp_path / "model.json"
    model.write_text(
        json.dumps(
            {
                "target": {"prices": {"dot": {"occupancy_per_mac_cycles": 0.01}}},
                "memory": {
                    "dram_service": {
                        "schema": "merlin.outer_memory_port_service",
                        "beat_bytes": 8,
                    }
                },
                "resources": [
                    {"name": "memory.dram." + k, "capacity": 1}
                    for k in ("read", "write")
                ],
            }
        )
    )
    pins = dict(
        scope_sha256="s",
        elf_sha256="e",
        scope_binding_sha256="b",
        model_sha256=sha256_file(model),
    )
    scope = dict(
        pins, begin_cycle=13, end_cycle=113, complete=True, unit="model_cycles"
    )
    binding = dict(begin_pc=16, end_pc=80, elf_sha256="e", scope_sha256="s")
    counts = {
        "target.class.dot": 2,
        "target.useful_shape_macs": 2000,
        "target.nominal_padded_macs": 4000,
        "modeled.dram.read_beats": 40,
        "modeled.dram.write_beats": 10,
        "modeled.dram_request_bytes": 400,
        "cpu_data.requested_read_bytes": 32,
        "cpu_data.requested_write_bytes": 10,
    }
    resources = [
        dict(
            name="cpu.issue",
            resource_id=1,
            active_cycles=70,
            busy_unit_cycles=70,
            capacity=1,
        ),
        dict(
            name="accelerator.queue",
            resource_id=2,
            active_cycles=60,
            busy_unit_cycles=100,
            capacity=2,
        ),
    ]
    report = dict(
        pins,
        execution_completed=True,
        scope_binding=binding,
        estimated_cycles=100,
        timing_complete=True,
        counter_windows=[dict(binding, instructions=65, estimated_cycles=100)],
        feature_counts=counts,
        scoped_resource_activity=dict(
            scope,
            resources=resources,
            overlaps=[dict(left=1, right=2, active_cycles=35)],
        ),
        scoped_source_actor_activity=dict(
            scope,
            actors=[
                dict(
                    name="dma",
                    availability="modeled",
                    active_cycles=50,
                    resident_unit_cycles=70,
                )
            ],
        ),
    )
    return model, report


def test_overlapping_resources_and_ideal_bound(sample, tmp_path):
    model, report = sample
    (tmp_path / "compile").mkdir()
    (tmp_path / "compile/input.placement.json").write_text(
        json.dumps(
            {
                "schema": "merlin.placement",
                "units": ["vpu"],
                "sites": [{"placed": "vpu"}, {"placed": "host"}],
                "sites_by_placement": {"vpu": 1, "host": 1},
                "dispatches": 1,
            }
        )
    )
    r = analyze(report, model_path=model, directory=tmp_path)
    assert not r["missing"] and r["placement"]["device_site_fraction"] == 0.5
    assert r["resources_overlap"][0]["either_cycles"] == 95
    assert r["host_device_overlap_bounds"] == {"lower": 30, "upper": 60}
    assert r["groups"]["all"]["reservation_fraction"] == pytest.approx(170 / 300)
    assert r["actors"]["dma"]["utilization"] is None
    assert r["intensity_macs_per_byte"]["dram"] == 5
    assert r["shape_efficiency"] == 0.5 and r["host_instructions"] == 65
    assert r["traffic_bytes"]["host_data"] == dict(read=32, write=10)
    assert (
        r["roofline"]["attainment"] == 0.4
        and r["roofline"]["compute_utilization"] == 0.2
    )
    assert feedback(r)["resource_active_cycles_and_utilization"][
        "accelerator.queue"
    ] == [60, 0.5]


def test_window_pins_and_counter_failures(sample):
    model, report = sample
    assert analyze(report | {"timing_complete": False}) is None
    assert analyze(report | {"estimated_cycles": 80}) is None
    assert analyze(report | {"counter_windows": []}) is None
    report["scoped_resource_activity"]["overlaps"][0]["active_cycles"] = 29
    report["scoped_source_actor_activity"]["elf_sha256"] = "other"
    report["feature_counts"]["modeled.dram_request_bytes"] += 1
    assert set(analyze(report, model_path=model)["missing"]) == {
        "resources",
        "actors",
        "roofline",
    }
    report["feature_counts"]["modeled.dram_request_bytes"] -= 1
    model.write_text(model.read_text() + " ")
    assert "roofline" in analyze(report, model_path=model)["missing"]


def test_export_keeps_untimed(sample, tmp_path):
    model, report = sample
    path = tmp_path / "verdict.json"
    profile = dict(timing_complete=True, activity=analyze(report, model_path=model))
    path.write_text(
        json.dumps(
            {
                "measured": {
                    "measure": {
                        "metrics": {
                            "profile_by_program": {"a": profile, "b": profile},
                            "lost_timing": ["a", "c"],
                        }
                    }
                }
            }
        )
    )
    summary = export(path, tmp_path / "out")
    assert summary["programs"] == 3 and summary["profiled"] == summary["roofs"] == 1
    with (tmp_path / "out/programs.csv").open() as stream:
        rows = list(csv.DictReader(stream))
        assert [r["cycles"] for r in rows] == ["", "100", ""]
        assert rows[1]["host_resource"] == "cpu.issue"
        assert rows[1]["host_reservation_fraction"] == "0.7"
        assert rows[1]["host_exceeds_service"] == "True"
        assert not rows[1]["host_exceeds_p95"]
        assert not rows[0]["host_resource"]


def test_work_volume_uses_canonical_shapes_only():
    from merlin.compiler.semantic.work import static_contractions

    site = {"kind": "integer", "placed": "device", "shape": [17, 98, 98, 98]}
    batched = {"kind": "integer", "placed": "host", "shape": [3, 4, 5, 3, 5, 6]}
    assert static_contractions([site, batched, site | {"kind": "elementwise"}]) == {
        "device": 163268,
        "host": 360,
    }
    assert static_contractions([site | {"shape": [17, 98, 97, 98]}]) == {}


def test_native_windows_preserve_source_work_across_placement_and_stride():
    from merlin.compiler.semantic.work import static_contractions

    window = {"kind": "integer", "placed": "unit", "shape": [2, 3, 9, 11, 5, 3, 3, 3]}
    source = window | {"output_shape": [2, 5, 4, 5]}
    lowered = {"kind": "integer", "placed": "unit", "shape": [40, 27, 27, 5]}
    assert static_contractions([source]) == static_contractions([lowered]) == {"unit": 5400}
    full = source | {"placed": "host", "output_shape": [2, 5, 7, 9]}
    assert static_contractions([source, full]) == {"unit": 5400, "host": 17010}
    # Neither unrecorded output extents nor mismatched channels justify a partial total.
    for bad in (window, window | {"output_shape": [2, 6, 4, 5]},
                source | {"shape": [2, 4, 9, 11, 5, 3, 3, 3]}):
        assert static_contractions([lowered, bad]) == {}


def test_single_measure_export(sample, tmp_path):
    model, report = sample
    profile = dict(timing_complete=True, activity=analyze(report, model_path=model))
    path = tmp_path / "verdict.json"
    path.write_text(
        json.dumps(
            {
                "metrics": {
                    "profile_by_program": {"case": profile},
                    "baseline_cycles_by_program": {"case": 200, "untimed": 80},
                    "speedup_by_program": {"case": 2},
                }
            }
        )
    )
    summary = export(path, tmp_path / "out")
    assert summary["programs"] == 2 and summary["profiled"] == 1
    with (tmp_path / "out/programs.csv").open() as stream:
        assert [r["speedup"] for r in csv.DictReader(stream)] == ["2", ""]


def test_incomplete_resource_trace_preserves_valid_cycles(sample):
    from merlin.oot.engines.drivers.annotated_spike import REPORT_SCHEMA, summarize

    model, report = sample
    report["scoped_resource_activity"]["complete"] = False
    profile = summarize(report | {"schema": REPORT_SCHEMA}, model_path=model)
    assert profile["estimated_cycles"] == 100 and profile["busy_cycles"] == {}
    assert "resources" in profile["activity"]["missing"]
    assert profile["activity"]["roofline"]["attainment"] == 0.4


def test_service_times_and_pressure_are_independent(sample):
    model, report = sample
    config = json.loads(model.read_text())
    config["target"]["hardware"] = {"reader_beat_bytes": 8, "writer_beat_bytes": 16}
    config["target"]["prices"].update(
        load={"occupancy_per_byte_cycles": 0.25},
        store={"occupancy_per_byte_cycles": 0.125},
    )
    model.write_text(json.dumps(config))
    report["model_sha256"] = sha256_file(model)
    report["feature_counts"].update(
        {"target.requested_read_bytes": 320, "target.requested_write_bytes": 80}
    )
    row = analyze(report, model_path=model)
    assert row["service"]["service_cycles"] == {
        "compute": 40,
        "dram.read": 40,
        "dram.write": 10,
        "dma.read": 80,
        "dma.write": 10,
    }
    assert row["service"]["limit"] == "dma.read"
    assert row["service"]["memory_to_compute"] == 2
    assert row["service"]["fraction"] == 0.8
    assert row["streams"]["dma.read"]["macs_per_byte"] == 6.25
    ceilings = row["service"]["ceilings"]
    assert ceilings["dma.read"] == 6.25 * 4
    assert ceilings["compute"] == row["shape_efficiency"] * row["roofline"]["peak_macs_per_cycle"]
    assert row["service"]["macs_per_cycle"] == min(ceilings.values())
    assert row["service"]["fraction"] == row["macs_per_cycle"] / min(ceilings.values())
    report["feature_counts"]["target.requested_read_bytes"] = 0
    assert analyze(report, model_path=model)["service"]["near_limit"] == [
        "compute",
        "dram.read",
    ]


def test_disjoint_calibration(sample, tmp_path):
    model, report = sample
    row = analyze(report, model_path=model)

    def grade(path, names, identity):
        profiles = {
            n: dict(
                timing_complete=True,
                model_sha256=identity,
                activity=row | {"elf_sha256": n},
            )
            for n in names
        }
        path.write_text(json.dumps({"metrics": {"profile_by_program": profiles}}))

    ref, test = tmp_path / "ref.json", tmp_path / "test.json"
    grade(ref, "abcde", "model")
    grade(test, "f", "model")
    summary = export(test, tmp_path / "out", calibration=ref)
    assert summary["calibration"]["p95_per_cycle"]["compute"] == 40
    changed = json.loads(test.read_text())
    changed["metrics"]["invocation_protocol"] = "first"
    test.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="invocation protocol"):
        export(test, tmp_path / "out", calibration=ref)
    grade(test, "a", "model")
    with pytest.raises(ValueError, match="overlap"):
        export(test, tmp_path / "out", calibration=ref)
    grade(test, "f", "other")
    with pytest.raises(ValueError, match="model mismatch"):
        export(test, tmp_path / "out", calibration=ref)


def test_independent_ticks(tmp_path):
    from merlin.oot.engines.drivers.counter_trace import observe

    pins = {"elf_sha256": "a" * 64, "scope_sha256": "b" * 64}
    header = dict(
        pins,
        schema="merlin.counter_trace.v1",
        source="rtl",
        monitor_sha256="c" * 64,
        cycles=3,
        pe_count=4,
        ports={"read": 8, "write": 8},
    )
    ticks = [
        dict(cycle=i, pe_mac_mask=mask, accepted_bytes=dict(read=r, write=w))
        for i, (mask, r, w) in enumerate([(0, 0, 0), (3, 8, 0), (15, 4, 8)])
    ]
    path = tmp_path / "trace.jsonl"

    def run(rows):
        path.write_text("".join(json.dumps(r) + "\n" for r in [header, *rows]))
        return observe(path, **pins)

    result = run(ticks)
    assert result["pe_utilization"] == 0.5
    assert result["memory_busy_cycles"] == result["simultaneous_cycles"] == 2
    assert result["activity"]["read"]["utilization"] == 0.5
    with pytest.raises(ValueError, match="tick"):
        run(ticks[1:])
    with pytest.raises(ValueError, match="truncated"):
        run(ticks[:-1])
    with pytest.raises(ValueError, match="lane"):
        run([ticks[0] | {"pe_mac_mask": 16}])
    with pytest.raises(ValueError, match="scope"):
        observe(path, **(pins | {"scope_sha256": "e" * 64}))


def test_host_inventory_includes_operations_outside_placement(tmp_path):
    from merlin.oot.engines.drivers.activity import host_loops

    path = tmp_path / "compile/host/buffers.mlir"
    assert host_loops(tmp_path) is None
    path.parent.mkdir(parents=True)
    path.write_text("""
    builtin.module {
      func.func @add(%a: memref<3xi32>, %b: memref<3xi32>, %c: memref<3xi32>) {
        linalg.generic {indexing_maps = [affine_map<(i)->(i)>, affine_map<(i)->(i)>, affine_map<(i)->(i)>],
                        iterator_types = ["parallel"]}
            ins(%a, %b : memref<3xi32>, memref<3xi32>) outs(%c : memref<3xi32>) {
          ^bb0(%x: i32, %y: i32, %z: i32):
            %v = arith.addi %x, %y : i32
            linalg.yield %v : i32
        }
        func.return
      }
    }
    """)
    loop, = host_loops(tmp_path)
    assert loop["output_elements"] == 3
    assert loop["body"] == "arith.addi linalg.yield"
    assert loop["iterators"] == "parallel"


def test_host_copy_feedback_counts_payload_once_and_keeps_unknowns(sample, tmp_path):
    model, report = sample
    path = tmp_path / "compile/host/buffers.mlir"
    path.parent.mkdir(parents=True)
    path.write_text("""
    builtin.module {
      func.func @pack(%a: memref<3x5xi16>, %b: memref<3x5xi16>, %x: memref<?xi8>, %y: memref<?xi8>) {
        "memref.copy"(%a, %b) : (memref<3x5xi16>, memref<3x5xi16>) -> ()
        "memref.copy"(%x, %y) : (memref<?xi8>, memref<?xi8>) -> ()
        func.return
      }
    }
    """)
    row = feedback(analyze(report, model_path=model, directory=tmp_path))
    assert row["static_host_copies"] == {"sites": 2, "known_payload_bytes": 30, "unknown_sizes": 1}
    assert row["traffic_bytes"]["host_data"] == {"read": 32, "write": 10}


def test_host_contraction_feedback_distinguishes_requested_and_applied_lanes(sample, tmp_path):
    model, report = sample
    path = tmp_path / "compile/compile.json"
    path.parent.mkdir()
    stats = dict(sites=2, macs=240, blocked_macs=180, blocked_sites=1, max_width=6)
    receipt = {"contraction_lanes": 4, "static_fp_contractions": {**stats, "debug": "private"}}
    path.write_text(json.dumps({"schema": "merlin.oot.compile", "host_compilation": receipt}))
    row = feedback(analyze(report, model_path=model, directory=tmp_path))
    assert row["static_host_fp_contractions"] == {**stats, "lanes": 4}

    receipt["contraction_lanes"] = 8
    path.write_text(json.dumps({"schema": "merlin.runtime.host-phase.v1", **receipt}))
    assert analyze(report, directory=tmp_path)["static_host_fp_contractions"]["blocked_sites"] == 1
    receipt["static_fp_contractions"].update(blocked_macs=0, blocked_sites=0)
    path.write_text(json.dumps({"schema": "merlin.runtime.host-phase.v1", **receipt}))
    assert "static_host_fp_contractions" not in analyze(report, directory=tmp_path)
    receipt["static_fp_contractions"]["max_width"] = 1
    path.write_text(json.dumps({"schema": "merlin.runtime.host-phase.v1", **receipt}))
    assert analyze(report, directory=tmp_path)["static_host_fp_contractions"]["blocked_sites"] == 0


def test_issue_cost_excludes_custom_instructions_and_preserves_missing_data(sample):
    model, report = sample
    counts = report["feature_counts"]
    for invalid in (None, True, -1, 0, 66):
        counts["cpu.custom"] = invalid
        assert "issue" not in analyze(report, model_path=model)
    counts.update({"cpu.custom": 5, "cpu.divide": 0, "cpu.branch": 3})
    row = analyze(report, model_path=model)
    assert feedback(row)["issue"] == {
        "custom_instructions": 5, "other_instructions": 60, "other_per_custom": 12,
        "other_per_mac": 0.03, "instructions_per_mac": 65/2000, "divide": 0, "branch": 3,
    }
    assert "output_cost" not in row


def test_inventory_tracks_stored_values_and_rejects_changed_device_stage(tmp_path):
    from merlin.oot.engines.drivers.issue import device_sites

    source = """module {
      llvm.func @convert(%a: !llvm.ptr, %b: !llvm.ptr, %lo: i32, %hi: i32, %other: i8) {
        %v = llvm.load %a : !llvm.ptr -> i32
        %lower = llvm.intr.smax(%v, %lo) : (i32, i32) -> i32
        %upper = llvm.intr.smin(%lower, %hi) : (i32, i32) -> i32
        %byte = llvm.trunc %upper : i32 to i8
        llvm.store %byte, %b : i8, !llvm.ptr
        llvm.store %other, %b : i8, !llvm.ptr
        llvm.return
      }
    }"""
    path = tmp_path / "ir/device.mlir"
    path.parent.mkdir()
    path.write_text(source)
    (tmp_path / "compile.json").write_text(json.dumps({"stages": [{"level": "llvm", "ir": "ir/device.mlir"}]}))
    (tmp_path / "dispatch-lowering.json").write_text(json.dumps([{"device_ir_sha256": sha256_file(path)}]))
    assert device_sites(tmp_path)["clipped_store_sites"] == 1
    path.write_text(source.replace("store %byte", "store %other"))
    with pytest.raises(ValueError, match="does not match"):
        device_sites(tmp_path)


def test_assembly_buffer_requires_writes_and_address_use_on_the_same_allocation():
    from merlin.compiler.frontend.ir import parse_stage
    from merlin.oot.engines.drivers.issue import inventory

    source = """module {
      llvm.func @send(%x: i8, %other: !llvm.ptr, %index: i64) {
        %size = llvm.mlir.constant(96 : i32) : i32
        %tmp = llvm.alloca %size x i8 : (i32) -> !llvm.ptr
        %p = llvm.getelementptr %tmp[%index] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %x, %p : i8, !llvm.ptr
        %addr = llvm.ptrtoint %tmp : !llvm.ptr to i64
        "llvm.inline_asm"(%addr) <{asm_string = "", constraints = "r", has_side_effects}> : (i64) -> ()
        llvm.return
      }
    }"""
    key = "largest_asm_buffer_bytes"
    assert inventory(parse_stage(source))[key] == 96
    for altered in (source.replace("store %x, %p", "store %x, %other"),
                    source.replace("ptrtoint %tmp", "ptrtoint %other")):
        sites = inventory(parse_stage(altered))
        assert sites["stack_bytes"] == 96 and key not in sites


def test_output_normalization_follows_only_lossless_layouts():
    from merlin.compiler.frontend import ir
    from merlin.oot.engines.drivers.issue import _complete_output

    text = """builtin.module {
      func.func private @device() -> tensor<6x4xi8>
      func.func @forward() -> tensor<4x2x3xi8> {
        %v = func.call @device() : () -> tensor<6x4xi8>
        %x = tensor.expand_shape %v [[0, 1], [2]] output_shape [2, 3, 4]
             : tensor<6x4xi8> into tensor<2x3x4xi8>
        %d = tensor.empty() : tensor<4x2x3xi8>
        %y = linalg.transpose ins(%x : tensor<2x3x4xi8>) outs(%d : tensor<4x2x3xi8>)
             permutation = [2, 0, 1]
        func.return %y : tensor<4x2x3xi8>
      }
    }"""
    for source, expected in [(text, True), (text.replace("%d =", "%extra = arith.addi %v, %v : tensor<6x4xi8>\n %d ="), False)]:
        block = ir.entry_function(ir.parse(source)).body.block
        assert _complete_output(block, block.first_op) is expected


def test_movement_counts_only_known_denominators(sample):
    model, report = sample
    counters = report["feature_counts"]
    counters.update({"target.class.load": 4, "target.class.store": 0, "target.class.store_act1": 2,
                     "target.fences": 3, "target.posted.modeled_target_fence_wait_cycles": 11,
                     "target.posted.zero_row_requests": 5, "target.requested_read_bytes": 60,
                     "target.requested_write_bytes": 256, "device.requested_read_bytes": 192,
                     "target.posted.mshr_admission.device_read.wait_cycles": 34})
    row = feedback(analyze(report, model_path=model))
    assert row["unused_mac_slots"] == 2000
    assert row["movement"] == {"loads": 4, "bytes_per_load": 15, "stores": 2, "bytes_per_store": 128,
                               "read_admission_wait_cycles": 34, "device_read_per_requested_byte": 3.2,
                               "fences": 3, "fence_wait_cycles": 11, "zero_rows": 5}
    counters.update({"target.class.load": 0, "target.class.store": -1, "target.requested_read_bytes": 0})
    values = analyze(report, model_path=model)["movement"]
    assert "bytes_per_load" not in values and "bytes_per_store" not in values
    assert "device_read_per_requested_byte" not in values
