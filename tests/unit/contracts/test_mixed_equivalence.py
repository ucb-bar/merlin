"""CPU evidence covers physical bytes and independent logical arithmetic."""

import json

import pytest

from merlin.contracts import Design, load_design
from merlin.contracts.numerics.declarations import BinaryFloat, external_reduction
from merlin.contracts.numerics.dot import NarrowDot
from merlin.contracts.programming import Memory, SoftwareTarget
from merlin.testgen.support import mixed


@pytest.mark.parametrize(("target", "count"), [("atlas", 2), ("mx_gemmini", 3)])
def test_logical_reference_checks_every_word(target, count):
    design = load_design(f"examples/designs/{target}/spec")
    report = mixed.qualify_mixed(design)
    assert not report["device_executed"]
    assert len(report["rows"]) == count
    for row in report["rows"]:
        assert row["status"] == "sampled"
        assert row["comparison"] == {"mismatches": 0, "first": None}
        assert row["negative_control"]["mismatches"] > 0
        different = row["negative_control"]["first"]
        assert different["expected"] != different["observed"]
        assert len(row["packed_sha256"]) == 2 + int(row["seeded"])
        assert row["logical_shapes"][2] == row["tensor_abi"]["shapes"][2]
        if row["packed_format"]:
            assert row["logical_shapes"][:2] != row["tensor_abi"]["shapes"][:2]
    json.dumps(report, allow_nan=False)


def _machine(target, operation):
    dot = NarrowDot(operand=BinaryFloat("fp8.e4m3.raw", 4, 3, 7),
                    accumulator=BinaryFloat("bf16.raw", 8, 7, 127),
                    readout=BinaryFloat("fp32.raw", 8, 23, 127),
                    max_code=119, scale_bits=8, pack_exponents=(-6, 7))
    memory = (Memory("bus", 4096, 4, 4, "operand", banks=1), Memory("sum", 4096, 4, 2, "result", banks=1))
    stages = ["load_weights", "first_product", "next_product", "readout"]
    sw = SoftwareTarget(target, None, memory, (), (), {}, ()).software({"width": 4})
    sw["mappings"][operation] = {
        "operation": "matmul", "tile": [3, 7, 11], "operand_storage": "bus", "result_storage": "sum",
        "reduction": "ordered", "transpose_weights": False, "weight_slots": 1,
        "result": {"readout": {"dtype": "bf16.raw", "bits": 16}},
        "stages": [{"instruction": "DOT", "role": role, "controls": []} for role in stages],
    }

    def view(key, **fields):
        return dict(schema=f"merlin.design.{key}", target=target, unresolved=[], **fields)

    formats = {name: dot.accumulator.record() for name in ("partial_sum", "accumulator", "result")}
    formats["operand"] = dot.operand.record()
    return Design(
        sw, view("nums", formats=formats, functions={}, reductions={
            "ordered": external_reduction(unsupported="external CPU check"),
        }, policy=dot.rounded_mac(flush_subnormals=True, signed_zero=True)),
        view("isa", xlen=32, instructions=[{
            "id": "DOT", "priority": 0, "encoding": "word", "width": 32, "mask": 0xffffffff,
            "match": 3, "operands": [], "operand_domains": [],
        }]),
        view("app", matmuls=[], workloads=[], acceptance={}), {},
    )


def test_independent_unseeded_machine_renaming_and_wrong_cadence():
    design = _machine("Probe", "small")
    row, = mixed.qualify_mixed(design)["rows"]
    alias, = mixed.qualify_mixed(_machine("Other", "another"))["rows"]
    assert row["status"] == "sampled" and not row["seeded"]
    assert row["logical_shapes"] == [[3, 11], [11, 7], [3, 7]]
    assert alias == {**row, "mapping": "another"}
    design.numerics["policy"]["reduction_cadence"] = "per_block"
    refused, = mixed.qualify_mixed(design)["rows"]
    assert refused["status"] == "refused" and refused["semantics_sha256"] != row["semantics_sha256"]


def test_corrupted_physical_result_is_visible(monkeypatch):
    real = mixed.evaluate_virtual_tile

    def alter(*args):
        data = real(*args)
        return bytes([data[0] ^ 1]) + data[1:]

    monkeypatch.setattr(mixed, "evaluate_virtual_tile", alter)
    row, = mixed.qualify_mixed(_machine("Lab", "array"))["rows"]
    assert row["status"] == "mismatch"
    assert row["comparison"]["mismatches"] == 1
    assert row["comparison"]["first"]["cell"] == [0, 0]
