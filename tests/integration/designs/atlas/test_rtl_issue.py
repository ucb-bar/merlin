"""Observe AtlasCore boundaries in issued words, with assertions and a guarded DRAM frame."""

import os
import struct
import subprocess
from contextlib import nullcontext
from pathlib import Path

import pytest

from merlin.common.digest import sha256_file
from merlin.contracts import load_design
from merlin.contracts.isa.command_binding import load_command_binding
from merlin.contracts.numerics.elementwise import reference_table
from merlin.testgen.qualification.dependencies import matrix_chains, setting_chains
from merlin.testgen.qualification.native import delay, issue_cases
from merlin.tools.cca.images import raw_image
from merlin.tools.cca.word_image import check_image

pytestmark = pytest.mark.skipif(not os.getenv("MERLIN_ATLAS_CORE"), reason="needs an assertion-enabled AtlasCore")


@pytest.fixture(scope="module")
def design():
    runner = Path(os.environ["MERLIN_ATLAS_CORE"])
    assert sha256_file(runner) == os.environ["MERLIN_ATLAS_CORE_SHA256"]
    return load_design("examples/designs/atlas/spec")


@pytest.fixture(scope="module")
def binding():
    if facts := os.getenv("MERLIN_ATLAS_FACTS"):
        return load_command_binding(Path("examples/designs/atlas/spec"), Path(facts))


def run(tmp_path, code, inputs, result, error=None):
    guard = bytes([0x5a]) * 32
    frame = guard + inputs
    (tmp_path / "initial.bin").write_bytes(frame + bytes([0x5a]) * len(result) + guard)
    (tmp_path / "expected.bin").write_bytes(frame + result + guard)
    (tmp_path / "program.bin").write_bytes(code)
    runner = Path(os.environ["MERLIN_ATLAS_CORE"]).resolve()
    p = subprocess.run([runner, "program.bin"], cwd=tmp_path, text=True, capture_output=True, timeout=60, check=False)
    if error:
        assert p.returncode and error in p.stdout + p.stderr, p.stdout + p.stderr
    else:
        assert p.returncode == 0 and " mismatches=0\n" in p.stdout, p.stdout + p.stderr


def dma(direction, channel, local, host, size):
    return "DMA_" + direction + "_ANY", {"channel": channel, "local_address_register": local // 4,
                                        "host_address_register": 0x90000000 + host, "size_register": size}


def load(reg, slot):
    return "VLOAD", {"destination": reg, "rs1": slot * 256, "offset": 0}


def store(reg, slot):
    return "VSTORE", {"source": reg, "rs1": slot * 256, "offset": 0}


def golden(op):
    # x @ identity. Keep both the signed BF16 product and the lane result.
    inputs = bytes((0x38, 0xb8, 0x40, 0xc0)[(r + c // 3) % 4] for r in range(32) for c in range(32))
    identity = bytes(0x38 if i % 33 == 0 else 0 for i in range(1024))
    product = [(0x3f80, 0xbf80, 0x4000, 0xc000)[(r + c // 3) % 4]
               for half in (0, 16) for r in range(32) for c in range(half, half + 16)]
    # The four inputs are ±1 and ±2. Adding doubles them and multiplication squares them.
    result = {
        "VRELU": [0 if v & 0x8000 else v for v in product],
        "VADD_BF16": [v + 0x80 for v in product],
        "VSUB_BF16": [0] * len(product),
        "VMUL_BF16": [0x3f80 if v & 0x7fff == 0x3f80 else 0x4080 for v in product],
    }
    output = struct.pack("<2048H", *product, *result[op])
    return inputs + identity, output


def check(binding, design, code, error=None):
    if binding:
        with pytest.raises(ValueError, match=error) if error else nullcontext():
            check_image(raw_image("program.bin", code), binding, design)


@pytest.mark.parametrize("high", [False, True])
def test_matrix_to_vector(tmp_path, design, binding, high):
    checked = set()
    for mapping, lane, steps in matrix_chains(design, 0x90000000, high=high):
        op = design.software["elementwise_mappings"][lane]["instruction"]["id"]
        inputs, output = golden(op)
        stages = {s["role"]: s["instruction"] for s in design.software["mappings"][mapping]["stages"]}
        push, multiply, pop = (stages[role] for role in ("load_weights", "first_product", "readout"))
        errors = {
            ("VLOAD", "VLOAD"): "VLOAD path is busy",
            ("VLOAD", push): "MREG RAW hazard",
            (multiply, pop): "row-0 writeback",
            (pop, op): "MREG RAW hazard",
            (op, "VSTORE"): "MREG RAW hazard",
            ("VSTORE", "VSTORE"): "VSTORE path is busy",
        }
        if mapping == "mxu1_matmul":
            errors[push, multiply] = "wslot currently being written"
        observed = set()
        for edge, offset, code in issue_cases(design, steps):
            check(binding, design, code, "before ready" if offset < 0 else None)
            run(tmp_path, code, inputs, output, errors[edge] if offset < 0 else None)
            observed.add((edge, offset))
        assert observed == {(None, 0)} | {(e, o) for e in errors for o in (-1, 1)}
        checked.add((mapping, op))
    assert checked == {(m, op) for m in ("mxu0_matmul", "mxu1_matmul")
                       for op in ("VRELU", "VADD_BF16", "VSUB_BF16", "VMUL_BF16")}


def test_consumer_needs_the_dma_wait(tmp_path, design, binding):
    inputs, output = golden("VRELU")
    _, _, steps = next(row for row in matrix_chains(design, 0x90000000) if row[1] == "relu")
    (_, _, early), = issue_cases(design, steps, omit_wait="DMA_LOAD_ANY")
    check(binding, design, early, "before DMA wait")
    run(tmp_path, early, inputs, output, "mismatches=2304")


@pytest.mark.parametrize("fill", ["VLI_ALL", "VLI_ROW"])
def test_both_registers_of_a_fill_are_ready_before_use(tmp_path, design, binding, fill):
    row = struct.pack("<16H", *([0x4080] * 16))  # 2 * 2 in BF16
    result = (row * 32 if fill == "VLI_ALL" else row.ljust(1024, b"\0")) * 2
    drain = delay(design.isa, design.software["timing"]["transfers"]["VSTORE"])
    steps = [[(fill, {"destination": 2, "immediate": 0x4000}),
              ("VMUL_BF16", {"destination": 0, "lhs": 2, "rhs": 2}),
              store(0, 0), store(1, 1), drain, dma("STORE", 0, 0, 0, len(result))]]
    offsets = []
    for edge, offset, code in issue_cases(design, steps):
        if edge is None or edge == (fill, "VMUL_BF16"):
            check(binding, design, code, "before ready" if offset < 0 else None)
            run(tmp_path, code, b"", result, "MREG RAW hazard" if offset < 0 else None)
            offsets.append(offset)
    assert sorted(offsets) == [-1, 0, 1]


def test_loaded_scale_replaces_the_immediate(tmp_path, design, binding):
    inputs = bytes([127, 128, 129, 130]) + bytes(1020)
    pack = "VFP8PACK", {"destination": 2, "source": 0}
    cases = list(setting_chains(design, pack, previous=126, address=3))
    assert [c[-1][1]["scale_register"] for c in cases] == [0, 31]
    for chain in cases:
        # Keep both the register dependency and the pack writeback outside the setting probe.
        steps = [[dma("LOAD", 0, 0, 0, 32), ("VLI_ALL", {"destination": 0, "immediate": 0x3f80}),
                  delay(design.isa, 100)], chain, [delay(design.isa, 128), store(2, 1),
                  delay(design.isa, design.software["timing"]["transfers"]["VSTORE"]),
                  dma("STORE", 1, 1024, 1024, 1024)]]
        offsets = []
        for edge, offset, code in issue_cases(design, steps):
            assert edge is None or edge == ("SELD", "VFP8PACK")
            check(binding, design, code, "before ready" if offset < 0 else None)
            # One at the old scale 1/2 packs as two. At the loaded scale 1 it packs as one.
            run(tmp_path, code, inputs, bytes([0x40 if offset < 0 else 0x38]) * 1024)
            offsets.append(offset)
        assert sorted(offsets) == [-1, 0, 1]


def test_all_table_words(tmp_path, design):
    """Read back all BF16 input words through the physical vector lane, including internal tables."""
    words = struct.pack("<65536H", *range(65536))
    for name, rule in design.numerics["elementwise"].items():
        if rule["rounding"] != "table":
            continue
        op, = [mode["id"] for mode in design.isa["instructions"] for case in mode.get("cases", ())
               if (case.get("numerical") or {}).get("rule") == name]
        drain = delay(design.isa, design.software["timing"]["transfers"]["VSTORE"])
        steps = [[dma("LOAD", 0, 0, start, 2048), load(0, 0), load(1, 1),
                  (op, {"destination": 2, "source": 0}), delay(design.isa, 150),
                  store(2, 2), store(3, 3), drain,
                  dma("STORE", 1, 2048, len(words) + start, 2048)] for start in range(0, len(words), 2048)]
        _, _, code = next(issue_cases(design, steps))
        run(tmp_path, code, words, reference_table(rule))
