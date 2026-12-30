"""Test generated controllers under two service conditions with independent queue observations."""

import itertools
import json
import os
import subprocess
from pathlib import Path

import pytest

from merlin.common.digest import canonical_sha256
from merlin.contracts import load_design
from merlin.contracts.isa.command_binding import load_command_binding
from merlin.testgen.qualification.controller_order import _dma, compare_launches
from merlin.testgen.qualification.interleaving import compare_service, reconcile
from merlin.testgen.qualification.protocols import controllers
from merlin.testgen.qualification.replay import replay
from merlin.testgen.qualification.suite import encodings
from merlin.tools.cca.lifting import Program, lift
from merlin.tools.circt.configuration import rtl_declaration
from merlin.tools.circt.controller import _harness, decode, run_controller
from merlin.tools.circt.pressure import summarize
from tests.integration.contracts.test_native_streams import pinned

SPEC = Path("examples/designs/gemmini/spec")
PINS = rtl_declaration(SPEC.name, SPEC)[1]["controller_stream"]
SOURCES = json.loads((SPEC.parent / "provenance/sources.json").read_bytes())["sources"]["controller_rtl"]
SERVICE = ((1, 1), (9, 2))


def command_binding():
    return load_design(SPEC), load_command_binding(SPEC, Path(os.environ["MERLIN_CIRCT_FACTS"]) / "gemmini")


def command_target():
    if not os.environ.get("MERLIN_TEST_CONTROLLER_RTL"):
        pytest.skip("set MERLIN_TEST_CONTROLLER_RTL to the gen-collateral directory of the Gemmini Chipyard build "
                    "and MERLIN_CIRCT_FACTS to the merlin circt output root")
    return command_binding()


target = pytest.fixture(scope="module")(command_target)


def _simulators(root, top, service=SERVICE):
    rtl = pinned("MERLIN_TEST_CONTROLLER_RTL", "gemmini", "controller_rtl")
    assert top in PINS["modules"]
    built = {}
    for period, ready in service:
        work = root / f"{top}-{period}-{ready}"
        work.mkdir()
        harness = work / "stream.cpp"
        harness.write_text(_harness(PINS, top, period, ready))
        subprocess.run([
            "verilator", "--cc", "--exe", "--build", "--x-initial", "0", "--public-flat-rw",
            "--prefix", "Vcontroller", "--top-module", top, "-Wno-fatal", "-y", rtl, rtl / f"{top}.sv", harness,
        ], cwd=work, check=True, timeout=180)
        built[period, ready] = work / "obj_dir/Vcontroller"
    return built


def _compare(target, top, built, commands, prefix, out):
    design, target = target
    loops = [row["loop"] for row in replay(design, target, commands) if "loop" in row]
    _, low, width = PINS["selector"]
    rows = [[(int(c["word"], 0) >> low) & ((1 << width) - 1),
             *(int(c[k], 0) for k in PINS["payload"])] for c in commands]
    earlier = decode(target, PINS, [[i, *c] for i, c in enumerate(rows[:prefix])])
    host = [dict(name=e["command"], form=e["form"], operands={k: {"value": v} for k, v in e["operands"].items()})
            for e in earlier]
    reports = []
    for (period, ready), executable in built.items():
        raw, credits = run_controller(executable, PINS, rows, 500000, out)
        samples = out / "handshakes.txt"
        ports = list(PINS["completions"])
        summarize(samples, inputs=len(rows), outputs=raw, credits=credits, ports=ports, period=period, ready_period=ready)
        events = decode(target, PINS, raw)
        with samples.open() as log:
            queues = reconcile((list(map(int, line.split())) for line in log), ports, events, credits, prefix=host)
        assert queues["passthrough"] == prefix
        matched = compare_launches([loop["product_sequence"] for loop in loops], events)
        dma = _dma(loops, events)
        assert all(row["status"] == "matched" for row in dma.values()), dma
        reports.append(dict(design_sha256=design.sha256, input_sha256=canonical_sha256(rows), module=top,
                            source_sha256=canonical_sha256(SOURCES["sha256"]),
                            service=dict(period=period, ready_period=ready), queues=queues))
    result = compare_service(*reports)
    return len(loops), matched["checked"], len(events), result["order_changed"]


def convolution_inputs():
    if not os.getenv("MERLIN_TEST_CONTROLLER_CORPUS"):
        pytest.skip("set MERLIN_TEST_CONTROLLER_CORPUS to the directory of conv*.json command lists whose digest "
                    "examples/designs/gemmini/provenance/sources.json records as corpus_sha256")
    folder = Path(os.environ["MERLIN_TEST_CONTROLLER_CORPUS"])
    corpus = {p.stem: json.loads(p.read_bytes())["commands"] for p in sorted(folder.glob("conv*.json"))}
    assert canonical_sha256(corpus) == SOURCES["corpus_sha256"]
    return corpus


def test_convolution_command_corpus(target, tmp_path):
    corpus = convolution_inputs()
    built = _simulators(tmp_path, "LoopConv")
    totals = []
    for commands in corpus.values():
        # A host translation flush precedes two configurations passed through by the sequencer.
        assert int(commands[0]["word"], 0) >> 25 == 7
        totals.append(_compare(target, "LoopConv", built, commands[1:], 2, tmp_path))
    assert len(totals) == 17
    assert tuple(map(sum, zip(*totals, strict=True))) == (88, 59078, 77694, 8)


def _matrix(i, j, k, transpose, low_seed, shrink, full):
    """Launch raw words with three independent tails and a live third load context."""
    stride_a = 16 * (i if transpose & 1 else k)
    stride_b = 16 * (k if transpose & 2 else j)
    stride_out = 16 * j
    unit_scale = 0x3F800000 << 32
    load = unit_scale | (16 << 16) | 1
    rows = [
        (0, 4 | (1 << 16) | (transpose << 8), 1 << 48),
        (0, load, stride_a),
        (0, load | 8, stride_b),
        (0, load | 16 | (shrink << 2), stride_out * (1 if shrink else 4)),
        (0, 2, unit_scale | stride_out * (4 if full else 1)),
        (9, 3 | (4 << 16) | (5 << 32), i | (j << 16) | (k << 32)),
        (10, 0x81000000, 0x82000000),
        (11, 0x83000000, 0x84000000),
        (12, stride_a, stride_b),
        (13, stride_out, stride_out),
        (8, (low_seed << 2) | (full << 1), transpose),
    ]
    return [dict(word=hex((fn << 25) | 0x00B5307B), rs1=hex(a), rs2=hex(b)) for fn, a, b in rows]


@pytest.fixture(scope="module")
def matrix_controllers(tmp_path_factory):
    return _simulators(tmp_path_factory.mktemp("slots"), "LoopMatmul")


def test_matrix_command_corpus(target, tmp_path, matrix_controllers):
    built = matrix_controllers
    shapes = [(1, 1, 1), (2, 5, 3), (4, 3, 7)]
    cases = itertools.product(shapes, range(3), range(2), range(2), range(2))
    totals = []
    for dims, transpose, low_seed, shrink, full in cases:
        commands = _matrix(*dims, transpose, low_seed, shrink, full)
        totals.append(_compare(target, "LoopMatmul", built, commands, 5, tmp_path))
    assert tuple(map(sum, zip(*totals, strict=True))) == (72, 5520, 7232, 40)


def _single_product():
    setup = [(9, 0xF000F000F, 0x100010001), (10, 0x81000000, 0x82000000),
             (11, 0x83000000, 0x84000000), (12, 16, 16), (13, 16, 16)]
    return setup, (1 << 18) | (1 << 16) | 3


def test_launch_guard_in_binary_and_controller(target, tmp_path, matrix_controllers):
    """One physical product with all progress inputs generated from the ISA."""
    design, binding = target
    result = controllers(design.isa, dict(encodings(design.isa)))["LOOP_WS"]
    cases = result["progress"]["cases"]
    assert len(cases) == 32
    assert {case["registers"]["rs2"] for case in cases} == set(range(0, 256, 8))
    setup, control = _single_product()
    launch = Program("launch", "", "words", [], {}, [0x10B5307B])
    incomplete = lift(launch, binding, entry=0, registers={"a0": control}, budget=1)
    assert "indeterminate launch progress" in incomplete["status"]["reason"]
    assert not incomplete["hardware_loops"]
    for case in cases:
        mask = case["registers"]["rs2"]
        lifted = lift(launch, binding, entry=0, registers={"a0": control, "a1": mask}, budget=1)
        assert bool(lifted["hardware_loops"]) == case["can_start"]
        if not case["can_start"]:
            assert "launch cannot start" in lifted["status"]["reason"]
        commands = [*setup, (8, control, mask)]
        stream = "6 1024\n" + "".join(f"{f} {a} {b}\n" for f, a, b in commands)
        for executable in matrix_controllers.values():
            # Only the isolated controller receives the non-progressing input.
            sim = subprocess.run([executable], cwd=tmp_path, input=stream, text=True,
                                 capture_output=True, timeout=10, check=False)
            samples = [tuple(map(int, line.split())) for line in (tmp_path / "handshakes.txt").read_text().splitlines()]
            assert sum(line[1] and line[2] for line in samples) == len(commands)
            assert sim.returncode == (0 if case["can_start"] else 4)
            emitted = [int(line.split()[1]) for line in sim.stdout.splitlines()]
            expected = [(8, 2), (16, 1), (32, 14), (64, 6), (64, 4), (128, 3)]
            assert sorted(emitted) == sorted(fn for skip, fn in expected if not mask & skip)
            if mask == 0xF8:
                assert samples[-1][0] == 1023 and all(line[5:] == (1, 0, 0, 0) for line in samples[-900:])
            if mask & 64 and not mask & (32 | 128):
                assert emitted.index(3) < emitted.index(14)


def test_independent_stage_bases(target, tmp_path, matrix_controllers):
    """Read actual row offsets from the second launch under both service profiles."""
    design, binding = target
    setup, control = _single_product()
    probes = controllers(design.isa, dict(encodings(design.isa)))["LOOP_WS"]["rotation"]
    # The isolated controller has no DMA endpoint. No boundary address reaches a data bus.
    address = "LOOP_WS_CONFIG_ADDRS_DC.c_address"
    assert probes["sampled_fields"] == [address]
    assert len(probes["cases"]) == 3 * 4 * 31
    for case in probes["cases"]:
        fields = case["fields"]
        pointer = fields[address]
        flags = ("skip_load_a", "skip_load_b", "skip_load_d", "skip_execute", "skip_store",
                 "advance_accumulator", "scratchpad_only")
        mask = sum(fields[key] << bit for bit, key in enumerate(flags, start=3))
        first = setup.copy()
        first[2] = (11, 0x83000000, pointer)
        rows = [*first, (8, control, mask), *setup, (8, control, 0)]
        commands = [{"word": hex((fn << 25) | 0x00B5307B), "rs1": hex(a), "rs2": hex(b)} for fn, a, b in rows]
        before, after = [row["loop"]["rotation"] for row in replay(design, binding, commands) if "loop" in row]
        assert before["aligned"] and not any(before["base_rows"].values())
        for executable in matrix_controllers.values():
            raw, _ = run_controller(executable, PINS, rows, 2048, tmp_path)
            # Both controllers emit these single-tile commands in launch order within each port.
            last = {fn: rs2 & 0x3FF for cycle, fn, rs1, rs2 in raw}
            bases = {"seed": last[14], "product": last[6], "store": last[3]}
            assert bases == after["base_rows"] == case["next_base_rows"], (pointer, mask, raw)
