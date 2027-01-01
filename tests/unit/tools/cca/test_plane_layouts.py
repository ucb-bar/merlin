"""The producer's configuration is sampled on issue. A late precision change cannot fix earlier writes."""

import struct

import pytest

from merlin.common.digest import sha256_bytes
from merlin.contracts import load_design
from merlin.contracts.isa.execution import Execution
from merlin.tools.cca.lifting import Program, lift, load_target
from tests.unit.tools.cca.test_mx_dataflow import MX, _facts

LOAD = [(0, (16 << 16) | 1, 32), (0, (16 << 16) | 9, 16), (0, (16 << 16) | 17, 64), (0, 2, 64)]
SINGLE = (0, (1 << 16) | (3 << 14) | 4, 1 << 48)
PAIR = (0, SINGLE[1] | (2 << 12) | (2 << 10), 1 << 48)
A = (27, 0x85000000, 32)
B = (27, 0x86000000, 32 | (1 << 32))
MIRROR = (34, 1000 | (1 << 28) | (1 << 29) | (0x85000000 << 30), (1 << 32) | (32 << 16) | 32)


def product(*, resident=False, half=0, pad=0):
    return [
        (32, 32, 32), (26, (1 << 33) | (1 << 42) | (2 << 51) | (half << 60), 0),
        (9, pad, 0x200010001), (10, 0 if resident else 0x81000000, 0x82000000),
        (11, 0, 0x84000000), (12, 32, 16), (13, 16, 32), (24, 0, 8192), (8, 0, 0),
    ]


def physical(design, target, commands):
    ex = Execution(design, target)
    for index, (fn, a, b) in enumerate(commands):
        row = ex.issue(index, (fn << 25) | 0x00B5307B, registers={"rs1": a, "rs2": b})
    return row["loop"]


def from_instructions(target, commands):
    code, data = bytearray(), bytearray()
    for fn, a, b in commands:
        for rd, x in ((5, a), (6, b)):
            code += struct.pack("<I", (len(data) << 20) | (10 << 15) | (3 << 12) | (rd << 7) | 3)
            data += struct.pack("<Q", x)
        code += struct.pack("<I", (fn << 25) | (6 << 20) | (5 << 15) | (3 << 12) | 0x7B)
    code += struct.pack("<I", 0x8067)
    program = Program("scales", sha256_bytes(code + data), "elf",
                      [(0x1000, code, "code"), (0x2000, data, "data")], {"main": 0x1000},
                      code=[(0x1000, 0x1000 + len(code))])
    result = lift(program, target, entry="main", registers={"a0": 0x2000})
    assert result["status"]["reason"] == "returned from the entry"
    return result["hardware_loops"][-1]


@pytest.fixture(scope="module")
def check():
    spec = MX / "spec"
    target = load_target(spec, _facts())
    design = load_design(spec)

    def compare(setup, **kwargs):
        commands = LOAD + setup + product(**kwargs)
        direct = physical(design, target, commands)
        recovered = from_instructions(target, commands)
        assert direct["planes"] == recovered["planes"]
        assert direct["reduction"]["reduction"] == recovered["reduction"]["reduction"] == "mx_fp4"
        return direct["planes"]

    return compare


@pytest.mark.parametrize("producer", [A, MIRROR])
def test_activation_layout_is_not_retroactive(check, producer):
    assert check([PAIR, producer, B], resident=producer == MIRROR)["status"] == "matched"
    report = check([SINGLE, producer, PAIR, B], resident=producer == MIRROR)
    left, right = report["reads"]
    assert left["status"] == "layout_mismatch" and left["first_byte"] == 0
    assert left["layout"] == 1 and left["producers"] == [{"step": 5, "bytes": [0, 32], "layout": 0}]
    assert right["status"] == "matched"


def test_partial_overwrite_and_bank_selection(check):
    partial = (27, A[1], 8 | (16 << 33))
    setup = [PAIR, A, SINGLE, partial, PAIR, B]
    left = check(setup)["reads"][0]
    assert (left["status"], left["first_byte"]) == ("layout_mismatch", 16)
    assert check(setup + [partial])["status"] == "matched"
    assert check(setup, half=1)["status"] == "missing_producer"
    shifted = (27, A[1], 32 | (4096 << 33))
    assert check(setup + [shifted], half=1)["status"] == "matched"
    assert check([PAIR, A, B], pad=1 << 16)["status"] == "outside_domain"
    assert check([PAIR, A, B, (27, A[1], 32 | (1 << 54))])["status"] == "missing_producer"


def test_strided_inputs_can_overlap_without_shortening_the_packed_output(check):
    # Two host reads of 16 bytes overlap by eight. All 32 bytes land in the scale plane.
    overlapping = (A[0], A[1] | 8 << 40, 16 | 2 << 46)
    assert check([PAIR, overlapping, B])["status"] == "matched"
    spec = MX / "spec"
    ex = Execution(load_design(spec), load_target(spec, _facts()))
    fn, source, geometry = overlapping
    command = ex.issue(0, fn << 25 | 0x00B5307B, registers={"rs1": source, "rs2": geometry})
    assert command["host_reads"]["ranges"] == [[A[1], A[1] + 24]]
    assert command["plane_write"]["bytes"] == [0, 32]


@pytest.mark.parametrize("payload", [33, 32 | 8184 << 33, 32 | 4088 << 33 | 1 << 54])
def test_unsupported_plane_geometry_cannot_establish_producer(payload):
    spec = MX / "spec"
    ex = Execution(load_design(spec), load_target(spec, _facts()))
    command = ex.issue(0, A[0] << 25 | 0x00B5307B, registers={"rs1": A[1], "rs2": payload})
    assert "unbounded" in command["host_reads"]
    assert command["plane_write"] == {"status": "unresolved_write"}


@pytest.mark.parametrize("settings,bounds,launch,expected", [
    (0x1C004, 0x1000080008, 0x80000000238, [[0, 2048], [14336, 16384], [2048, 4096]]),
    (0x1C004, 0x800040004, 0x20000000238, [[0, 512], [15872, 16384], [512, 1024]]),
    (0x1E804, 0x800040004, 0x200000002B8, [[0, 512], [15872, 16384], None]),
    (0x1E804, 0x800040004, 0x20000000238, [[0, 512], [15872, 16384], [512, 2560]]),
])
def test_resident_rows_match_lifted_instructions(settings, bounds, launch, expected):
    spec = MX / "spec"
    target = load_target(spec, _facts())
    commands = [(0, settings, 1 << 48), (9, 0, bounds), (24, 0, 16384), (8, 0, launch)]
    direct = physical(load_design(spec), target, commands)
    recovered = from_instructions(target, commands)
    assert direct["local_rows"] == recovered["local_rows"]
    assert direct["capacity"] == recovered["capacity"]
    assert direct["capacity"][0]["required_rows"] == (64 if settings == 0x1C004 and bounds == 0x800040004 else 256)
    assert [row.get("rows") for row in recovered["local_rows"]] == expected
    if expected[-1] is None:
        assert recovered["local_rows"][-1]["status"] == "inactive"
    else:
        missing = from_instructions(target, commands[1:])
        assert missing["local_rows"][-1]["status"] == "unproved_conditions"


@pytest.mark.parametrize("settings,bounds", [
    (0x1C004, 0x800030004),  # Incomplete FP8 column group.
    (0x1E004, 0x800040004),  # Different activation and weight widths.
    (0x8001E804, 0x800040004),  # Invert only the weight format.
])
def test_unqualified_result_layout_keeps_input_ranges(settings, bounds):
    target = load_target(MX / "spec", _facts())
    commands = [(0, settings, 1 << 48), (9, 0, bounds), (24, 0, 16384), (8, 0, 0x20000000238)]
    lhs, rhs, out = from_instructions(target, commands)["local_rows"]
    assert lhs["status"] == rhs["status"] == "resolved"
    assert out["status"] == "unproved_conditions" and "rows" not in out
